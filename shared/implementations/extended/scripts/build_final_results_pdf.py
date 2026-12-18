#!/usr/bin/env python3
"""Build the final paper-study PDF, with a legacy seven-system fallback."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from agentic_solver.formal_protocol.manifest import canonical_sha256


SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)
LABELS = {
    "fixed_default": "Fixed default",
    "direct_one_shot": "Direct LLM (single)",
    "direct_best_of_n": "Direct LLM (Best-of-N)",
    "expert_guided_one_shot": "Expert-guided LLM (single)",
    "expert_guided_best_of_n": "Expert-guided LLM (Best-of-N)",
    "atsolver": "ATSolver",
    "best_of_n_seeded_atsolver": "Best-of-N + ATSolver",
}
SHORT = {
    "fixed_default": "Default",
    "direct_one_shot": "Direct-1",
    "direct_best_of_n": "Direct-N",
    "expert_guided_one_shot": "Expert-1",
    "expert_guided_best_of_n": "Expert-N",
    "atsolver": "ATSolver",
    "best_of_n_seeded_atsolver": "N+ATSolver",
}
OURS = {"atsolver", "best_of_n_seeded_atsolver"}
BASELINES = tuple(system for system in SYSTEMS if system not in OURS)
REGIMES = ("S", "M", "Q")
CATEGORY_DEFINITIONS: tuple[tuple[str, str, str, str, bool], ...] = (
    ("Correctness", "Contract satisfaction", "satisfaction_rate", "pct", True),
    ("Agent behavior", "Top-1 success", "top1", "pct", True),
    ("Provider", "Provider cost / workload", "provider_cost_per_run", "usd", False),
    ("Numerical cost", "Charged search time", "search_numerical_sec", "sec", False),
    ("Computation", "Trusted executions / workload", "trusted_execs_per_run", "num", False),
    ("Convergence", "Median worst true residual", "worst_residual_median", "sci", False),
    ("Online cost", "Penalized TTFS", "ttfs_penalized_sec", "sec", False),
    ("Deployment", "Median workload wall time", "workload_wall_sec_median", "sec", False),
    ("Resource", "Max cgroup peak / budget", "peak_budget_fraction_max", "pct", False),
    ("Lifecycle", "Setup reuse rate", "setup_reuse_rate", "pct", True),
    ("Reliability", "Invalid proposal rate", "invalid_rate", "pct", False),
)

NAVY = "#17324D"
TEAL = "#187C7B"
GOLD = "#D5902F"
RED = "#B44B4B"
GRAY = "#6A7785"
LIGHT_BLUE = colors.HexColor("#EAF1F7")
LIGHT_GOLD = colors.HexColor("#FFF2D8")
LIGHT_GRAY = colors.HexColor("#F5F6F7")


def _float(value: Any, default: float | None = None) -> float | None:
    if value in {None, "", "None", "nan", "NaN"}:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _median(values: list[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return statistics.median(observed) if observed else None


def _mean(values: list[float | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return statistics.fmean(observed) if observed else None


def _fmt(value: float | None, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{100.0 * value:.1f}"
    if kind == "usd":
        return f"{value:.4f}"
    if kind == "sec":
        return f"{value:.2f}"
    if kind == "int":
        return f"{value:.0f}"
    if kind == "sci":
        return f"{value:.2e}"
    return f"{value:.3f}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _metric_rows(aggregate_dir: Path) -> dict[str, list[dict[str, str]]]:
    rows = {}
    for system in SYSTEMS:
        path = aggregate_dir / "systems" / system / "private_run_metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing system aggregate: {path}")
        rows[system] = _read_csv(path)
        if len(rows[system]) != 620:
            raise ValueError(f"{system} has {len(rows[system])} rows, expected 620")
    return rows


def _validate_complete_aggregate(aggregate_dir: Path) -> None:
    audit_path = aggregate_dir / "COMPLETENESS_AUDIT.json"
    comparison_path = aggregate_dir / "comparison" / "final_core_comparison.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"missing completeness audit: {audit_path}")
    if not comparison_path.is_file():
        raise FileNotFoundError(f"missing seven-system comparison: {comparison_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "complete"
        or int(audit.get("system_count", -1)) != len(SYSTEMS)
        or int(audit.get("campaign_count_per_system", -1)) != 620
        or int(audit.get("total_campaign_count", -1)) != 4_340
    ):
        raise ValueError("aggregate completeness audit is not the full 7 x 620 run")
    if (
        comparison.get("status") != "complete"
        or int(comparison.get("matched_unit_count", -1)) != 620
        or tuple(comparison.get("systems") or ()) != SYSTEMS
    ):
        raise ValueError("comparison is not the canonical matched seven-system result")
    registry_path = aggregate_dir / "systems" / SYSTEMS[0] / "formal_metric_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registered_categories = {
        str(row["category"]) for row in registry.get("metrics") or []
    }
    selected_categories = {
        category.lower().replace(" ", "_")
        for category, _label, _field, _kind, _higher in CATEGORY_DEFINITIONS
    }
    if registered_categories != selected_categories:
        raise ValueError(
            "PDF category coverage drift: "
            f"missing={sorted(registered_categories - selected_categories)}, "
            f"extra={sorted(selected_categories - registered_categories)}"
        )


def _run_metrics(rows: list[dict[str, str]], *, penalty: float) -> dict[str, float | None]:
    count = len(rows)
    satisfied = [_bool(row.get("satisfied")) for row in rows]
    ttfs = [
        _float(row.get("time_to_first_verified_solution_sec"), penalty)
        if ok
        else penalty
        for row, ok in zip(rows, satisfied, strict=True)
    ]
    reuse = sum(float(row.get("setup_reuse_event_count") or 0) for row in rows)
    lifecycle = sum(float(row.get("lifecycle_event_count") or 0) for row in rows)
    convergence_counts = Counter()
    for row in rows:
        for item in str(row.get("convergence_pattern_counts") or "").split(";"):
            if ":" not in item:
                continue
            label, raw = item.rsplit(":", 1)
            try:
                convergence_counts[label] += int(raw)
            except ValueError:
                pass
    convergence_total = sum(convergence_counts.values())
    triggered_repairs = [
        row for row in rows if _bool(row.get("execution_recovery_triggered"))
    ]
    return {
        "run_count": float(count),
        "satisfaction_rate": _mean([float(value) for value in satisfied]),
        "task_correct_rate": _mean([float(_bool(row.get("task_correct"))) for row in rows]),
        "coverage": _mean([_float(row.get("best_achieved_coverage"), 0.0) for row in rows]),
        "top1": _mean([float(_bool(row.get("top1_success"))) for row in rows]),
        "repair": _mean(
            [
                float(_bool(row.get("execution_recovery_success")))
                for row in triggered_repairs
            ]
        ),
        "ttfs_penalized_sec": _median(ttfs),
        "selected_numerical_sec": _median(
            [
                _float(row.get("best_verified_execution_time_sec"))
                for row, ok in zip(rows, satisfied, strict=True)
                if ok
            ]
        ),
        "search_numerical_sec": _median(
            [_float(row.get("charged_search_numerical_cost_sec")) for row in rows]
        ),
        "provider_calls_per_run": sum(
            float(row.get("provider_call_count") or 0) for row in rows
        )
        / count,
        "tokens_k_per_run": sum(
            float(row.get("input_tokens") or 0) + float(row.get("output_tokens") or 0)
            for row in rows
        )
        / (1000.0 * count),
        "provider_cost_per_run": sum(
            float(row.get("provider_cost_usd") or 0.0) for row in rows
        )
        / count,
        "provider_latency_per_run": sum(
            float(row.get("provider_latency_sec") or 0.0) for row in rows
        )
        / count,
        "invalid_rate": _mean(
            [_float(row.get("invalid_proposal_rate"), 0.0) for row in rows]
        ),
        "trusted_execs_per_run": sum(
            float(row.get("trusted_execution_count") or 0) for row in rows
        )
        / count,
        "accepted_execs_per_run": sum(
            float(row.get("accepted_execution_count") or 0) for row in rows
        )
        / count,
        "infrastructure_failure_rate": _mean(
            [float(_bool(row.get("infrastructure_failure"))) for row in rows]
        ),
        "native_crash_rate": _mean(
            [float(int(row.get("native_action_crash_count") or 0) > 0) for row in rows]
        ),
        "peak_budget_fraction_max": max(
            (_float(row.get("peak_rss_fraction_of_budget"), 0.0) or 0.0 for row in rows),
            default=0.0,
        ),
        "retained_rss_mib_median": (
            (_median([_float(row.get("retained_rss_bytes")) for row in rows]) or 0.0)
            / (1024.0 * 1024.0)
        ),
        "workload_wall_sec_median": _median(
            [_float(row.get("workload_wall_time_sec")) for row in rows]
        ),
        "setup_reuse_rate": reuse / lifecycle if lifecycle else 0.0,
        "lifecycle_events_per_run": lifecycle / count,
        "worst_residual_median": _median(
            [_float(row.get("worst_true_relative_residual")) for row in rows]
        ),
        "progressing_history_rate": (
            convergence_counts["progressing"] / convergence_total
            if convergence_total
            else None
        ),
    }


def _all_metrics(
    rows_by_system: dict[str, list[dict[str, str]]], *, penalty: float
) -> dict[tuple[str, str], dict[str, float | None]]:
    result = {}
    for system, rows in rows_by_system.items():
        result[(system, "ALL")] = _run_metrics(rows, penalty=penalty)
        for regime in REGIMES:
            result[(system, regime)] = _run_metrics(
                [row for row in rows if row.get("regime") == regime],
                penalty=penalty,
            )
    return result


def _save_quality_plot(metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.0), sharey=True)
    y = np.arange(len(SYSTEMS))
    markers = (("satisfaction_rate", "Satisfaction", "o"), ("coverage", "Coverage", "s"), ("top1", "Top-1", "^"))
    for axis, regime in zip(axes, REGIMES, strict=True):
        for field, label, marker in markers:
            values = [100.0 * float(metrics[(system, regime)][field] or 0.0) for system in SYSTEMS]
            axis.scatter(values, y, s=38, marker=marker, label=label, zorder=3)
        axis.set_title(f"Regime {regime}", color=NAVY, fontweight="bold")
        axis.set_xlim(-2, 102)
        axis.set_xlabel("Rate (%)")
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        axis.set_yticks(y, [SHORT[system] for system in SYSTEMS])
        axis.invert_yaxis()
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )
    fig.suptitle("Quality and search outcomes by regime", color=NAVY, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_pareto_plot(metrics: dict, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10.6, 5.4))
    for system in SYSTEMS:
        x = float(metrics[(system, "ALL")]["provider_cost_per_run"] or 0.0)
        y = 100.0 * float(metrics[(system, "ALL")]["satisfaction_rate"] or 0.0)
        color = GOLD if system in OURS else TEAL
        marker = "*" if system in OURS else "o"
        size = 130 if system in OURS else 65
        axis.scatter(x, y, s=size, marker=marker, color=color, edgecolor=NAVY, linewidth=0.7, zorder=3)
        axis.annotate(SHORT[system], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axis.set_xscale("symlog", linthresh=1e-5)
    axis.set_xlabel("Mean provider cost per workload (USD, symlog)")
    axis.set_ylabel("Satisfaction rate (%)")
    axis.set_title("End-to-end cost-quality frontier", color=NAVY, fontsize=15, fontweight="bold")
    axis.grid(color="#D9DEE3", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_cost_plot(metrics: dict, path: Path) -> None:
    fields = (
        ("provider_calls_per_run", "Provider calls / workload"),
        ("tokens_k_per_run", "Tokens / workload (k)"),
        ("search_numerical_sec", "Charged search numerical time (s)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True)
    y = np.arange(len(SYSTEMS))
    bar_colors = [GOLD if system in OURS else TEAL for system in SYSTEMS]
    for axis, (field, title) in zip(axes, fields, strict=True):
        values = [float(metrics[(system, "ALL")][field] or 0.0) for system in SYSTEMS]
        axis.barh(y, values, color=bar_colors, alpha=0.88)
        axis.set_title(title, color=NAVY, fontsize=10, fontweight="bold")
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        axis.set_yticks(y, [SHORT[system] for system in SYSTEMS])
        axis.invert_yaxis()
    fig.suptitle("Provider and numerical cost decomposition", color=NAVY, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_reliability_plot(metrics: dict, path: Path) -> None:
    fields = (
        ("invalid_rate", "Invalid proposal rate"),
        ("infrastructure_failure_rate", "Infrastructure failure rate"),
        ("native_crash_rate", "Native action crash rate"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True)
    y = np.arange(len(SYSTEMS))
    bar_colors = [GOLD if system in OURS else RED for system in SYSTEMS]
    for axis, (field, title) in zip(axes, fields, strict=True):
        values = [100.0 * float(metrics[(system, "ALL")][field] or 0.0) for system in SYSTEMS]
        axis.barh(y, values, color=bar_colors, alpha=0.86)
        axis.set_title(title, color=NAVY, fontsize=10, fontweight="bold")
        axis.set_xlabel("Rate (%)")
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        axis.set_yticks(y, [SHORT[system] for system in SYSTEMS])
        axis.invert_yaxis()
    fig.suptitle("Reliability and fail-closed behavior", color=NAVY, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_resource_plot(metrics: dict, path: Path) -> None:
    fields = (
        ("peak_budget_fraction_max", "Max cgroup peak / budget", 100.0, "%"),
        ("setup_reuse_rate", "Setup reuse / lifecycle event", 100.0, "%"),
        ("workload_wall_sec_median", "Median workload wall time", 1.0, "s"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True)
    y = np.arange(len(SYSTEMS))
    bar_colors = [GOLD if system in OURS else TEAL for system in SYSTEMS]
    for axis, (field, title, scale, unit) in zip(axes, fields, strict=True):
        values = [scale * float(metrics[(system, "ALL")][field] or 0.0) for system in SYSTEMS]
        axis.barh(y, values, color=bar_colors, alpha=0.88)
        axis.set_title(title, color=NAVY, fontsize=10, fontweight="bold")
        axis.set_xlabel(unit)
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        axis.set_yticks(y, [SHORT[system] for system in SYSTEMS])
        axis.invert_yaxis()
    fig.suptitle("Resource, lifecycle, and deployment behavior", color=NAVY, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _best_indices(values: list[float | None], higher: bool) -> set[int]:
    observed = [value for value in values if value is not None]
    if not observed:
        return set()
    best = max(observed) if higher else min(observed)
    tolerance = max(1e-12, abs(best) * 1e-9)
    return {
        index
        for index, value in enumerate(values)
        if value is not None and abs(value - best) <= tolerance
    }


def _main_table(
    metrics: dict,
    regime: str,
    styles: dict[str, ParagraphStyle],
) -> Table:
    columns = (
        ("satisfaction_rate", "Sat. up", "pct", True),
        ("coverage", "Cov. up", "pct", True),
        ("top1", "Top-1 up", "pct", True),
        ("repair", "Repair up", "pct", True),
        ("ttfs_penalized_sec", "TTFS down", "sec", False),
        ("search_numerical_sec", "Num. s down", "sec", False),
        ("provider_calls_per_run", "Calls down", "num", False),
        ("tokens_k_per_run", "Tok. k down", "num", False),
        ("provider_cost_per_run", "USD down", "usd", False),
        ("invalid_rate", "Invalid down", "pct", False),
    )
    best = {
        field: _best_indices(
            [metrics[(system, regime)][field] for system in SYSTEMS], higher
        )
        for field, _label, _kind, higher in columns
    }
    data = [["Method", "n", *[label for _field, label, _kind, _higher in columns]]]
    for system_index, system in enumerate(SYSTEMS):
        row = [LABELS[system], _fmt(metrics[(system, regime)]["run_count"], "int")]
        for field, _label, kind, _higher in columns:
            value = metrics[(system, regime)][field]
            text = _fmt(value, kind)
            if system_index in best[field]:
                text = f"<b>{text}</b>"
            row.append(Paragraph(text, styles["cell_center"]))
        data.append(row)
    widths = [47 * mm, 10 * mm] + [18.5 * mm] * len(columns)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.7),
        ("LEADING", (0, 0), (-1, -1), 8.0),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, 0), 1.2, colors.HexColor(NAVY)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor(NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        # Keep all three regime blocks together on one landscape A4 page.  The
        # cells remain legible at 6.7 pt while the tighter padding avoids an
        # orphaned two-row continuation page for Regime Q.
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    for row_index, system in enumerate(SYSTEMS, start=1):
        if system in OURS:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), LIGHT_GOLD))
            commands.append(("FONTNAME", (0, row_index), (0, row_index), "Helvetica-Bold"))
    table.setStyle(TableStyle(commands))
    return table


def _category_table(metrics: dict, styles: dict[str, ParagraphStyle]) -> Table:
    data = [["Metric category", "Selected metric", "Direction", "Best baseline", "ATSolver", "N + ATSolver"]]
    for category, label, field, kind, higher in CATEGORY_DEFINITIONS:
        baseline_values = [(system, metrics[(system, "ALL")][field]) for system in BASELINES]
        observed = [(system, value) for system, value in baseline_values if value is not None]
        best_system, best_value = (
            (max(observed, key=lambda item: item[1]) if higher else min(observed, key=lambda item: item[1]))
            if observed
            else ("", None)
        )
        data.append(
            [
                category,
                label,
                "Higher" if higher else "Lower",
                f"{SHORT.get(best_system, 'n/a')}: {_fmt(best_value, kind)}",
                _fmt(metrics[("atsolver", "ALL")][field], kind),
                _fmt(metrics[("best_of_n_seeded_atsolver", "ALL")][field], kind),
            ]
        )
    table = Table(
        data,
        colWidths=[31 * mm, 53 * mm, 20 * mm, 42 * mm, 30 * mm, 34 * mm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("LEADING", (0, 0), (-1, -1), 8.6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
                ("BACKGROUND", (4, 1), (-1, -1), LIGHT_GOLD),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9D0D6")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _atsolver_rank_table(metrics: dict) -> list[list[str]]:
    candidates: tuple[tuple[str, str, bool, str], ...] = (
        ("Satisfaction", "satisfaction_rate", True, "pct"),
        ("Task correctness", "task_correct_rate", True, "pct"),
        ("Coverage", "coverage", True, "pct"),
        ("Top-1", "top1", True, "pct"),
        ("Repair success", "repair", True, "pct"),
        ("Invalid proposals", "invalid_rate", False, "pct"),
        ("Infrastructure failures", "infrastructure_failure_rate", False, "pct"),
        ("Native crashes", "native_crash_rate", False, "pct"),
        ("Penalized TTFS", "ttfs_penalized_sec", False, "sec"),
        ("Search numerical time", "search_numerical_sec", False, "sec"),
        ("Provider calls", "provider_calls_per_run", False, "num"),
        ("Provider cost", "provider_cost_per_run", False, "usd"),
    )
    ranked = []
    for label, field, higher, kind in candidates:
        ordered = sorted(
            SYSTEMS,
            key=lambda system: (
                metrics[(system, "ALL")][field] is None,
                -(metrics[(system, "ALL")][field] or 0.0)
                if higher
                else (metrics[(system, "ALL")][field] or 0.0),
            ),
        )
        for system in OURS:
            ranked.append(
                (
                    ordered.index(system) + 1,
                    label,
                    LABELS[system],
                    _fmt(metrics[(system, "ALL")][field], kind),
                )
            )
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    # Eight rows keep the strongest observed ATSolver-family metrics together
    # with the complete 11-category table on one landscape A4 page.
    return [[str(rank), metric, system, value] for rank, metric, system, value in ranked[:8]]


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=30,
            textColor=colors.HexColor(NAVY),
            alignment=TA_LEFT,
            spaceAfter=6 * mm,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            textColor=colors.HexColor(GRAY),
            spaceAfter=5 * mm,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor(NAVY),
            spaceAfter=4 * mm,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor(TEAL),
            spaceBefore=2 * mm,
            spaceAfter=2 * mm,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor(NAVY),
            spaceAfter=3 * mm,
        ),
        "note": ParagraphStyle(
            "Note",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor(GRAY),
            spaceAfter=2 * mm,
        ),
        "banner": ParagraphStyle(
            "Banner",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor(NAVY),
            backColor=LIGHT_GOLD,
            borderColor=colors.HexColor(GOLD),
            borderWidth=0.6,
            borderPadding=8,
            spaceAfter=5 * mm,
        ),
        "cell_center": ParagraphStyle(
            "CellCenter",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=6.7,
            leading=8,
            alignment=TA_CENTER,
        ),
    }


def _page(canvas, doc, commit: str) -> None:
    canvas.saveState()
    width, _height = landscape(A4)
    canvas.setStrokeColor(colors.HexColor("#D6DCE1"))
    canvas.line(14 * mm, 11 * mm, width - 14 * mm, 11 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor(GRAY))
    canvas.drawString(14 * mm, 7 * mm, f"ATSolver seven-system results | GitHub main {commit}")
    canvas.drawRightString(width - 14 * mm, 7 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(
    *,
    aggregate_dir: Path,
    output: Path,
    temp_dir: Path,
    commit: str,
    run_label: str,
    failure_penalty_sec: float,
) -> None:
    _validate_complete_aggregate(aggregate_dir)
    rows_by_system = _metric_rows(aggregate_dir)
    metrics = _all_metrics(rows_by_system, penalty=failure_penalty_sec)
    temp_dir.mkdir(parents=True, exist_ok=True)
    charts = {
        "quality": temp_dir / "quality-by-regime.png",
        "pareto": temp_dir / "cost-quality-pareto.png",
        "cost": temp_dir / "cost-decomposition.png",
        "reliability": temp_dir / "reliability.png",
        "resource": temp_dir / "resource-lifecycle.png",
    }
    _save_quality_plot(metrics, charts["quality"])
    _save_pareto_plot(metrics, charts["pareto"])
    _save_cost_plot(metrics, charts["cost"])
    _save_reliability_plot(metrics, charts["reliability"])
    _save_resource_plot(metrics, charts["resource"])

    styles = _styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output),
        pagesize=landscape(A4),
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=16 * mm,
        title="ATSolver Seven-System Benchmark Results",
        author="ATSolver evaluation pipeline",
    )
    story = []
    story.append(Spacer(1, 9 * mm))
    story.append(Paragraph("ATSolver Seven-System Benchmark Results", styles["title"]))
    story.append(
        Paragraph(
            "Current-code baselines, S/M/Q benchmark population, provider cost, numerical cost, reliability, lifecycle, and resource evidence",
            styles["subtitle"],
        )
    )
    story.append(
        Paragraph(
            "DEVELOPMENT EVIDENCE - complete current-code evaluation for inspection. "
            "The source formal plans remain draft and are not claim-bearing paper evidence until the protocol artifacts are independently reviewed and sealed.",
            styles["banner"],
        )
    )
    overview = [
        ["Run", run_label, "GitHub main", commit],
        ["Population", "620 workloads (S=450, M=140, Q=30)", "Systems", "7 total: 5 baselines + 2 ATSolver systems"],
        ["Campaigns", "4,340 matched system-workload units", "Resource evidence", "Linux Slurm cgroup v2 (externally managed scope)"],
        ["Provider", "MiniMax-M2.7 for live systems", "Numerics", "Pinned serial HYPRE 3.1.0 and SuperLU 7.0.0"],
    ]
    overview_table = Table(overview, colWidths=[28 * mm, 78 * mm, 34 * mm, 104 * mm])
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BLUE),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(NAVY)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DE")),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([overview_table, Spacer(1, 5 * mm)])
    story.append(Paragraph("Systems in the current code", styles["h2"]))
    story.append(
        Paragraph(
            "Baselines: Fixed default; Direct LLM single and Best-of-N; Expert-guided LLM single and Best-of-N. "
            "Proposed systems: ATSolver and Best-of-N + ATSolver. The historical eight-baseline folder is not mixed into this report.",
            styles["body"],
        )
    )
    story.append(Paragraph("Reading rule", styles["h2"]))
    story.append(
        Paragraph(
            "Bold cells are the best observed value in each regime and column, including ties. Gold rows identify the two ATSolver-family systems. "
            "Failure-penalized TTFS uses the frozen 180 s analysis penalty; provider and numerical costs remain separately reported.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Main results table", styles["h1"]))
    story.append(
        Paragraph(
            "Each regime shows correctness/search quality, end-to-end cost, and reliability in the same compact style as the target paper table.",
            styles["note"],
        )
    )
    for regime in REGIMES:
        story.append(Paragraph(f"Regime {regime}", styles["h2"]))
        story.append(_main_table(metrics, regime, styles))
        story.append(Spacer(1, 1.5 * mm))

    story.extend([PageBreak(), Paragraph("Quality and search behavior", styles["h1"])])
    story.append(Image(str(charts["quality"]), width=250 * mm, height=98 * mm))
    story.append(Spacer(1, 2 * mm))
    story.append(
        Paragraph(
            "All values are evaluated simultaneously; the chart does not hide metrics behind a selector. Marker shape distinguishes satisfaction, coverage, and first-proposal success.",
            styles["note"],
        )
    )

    story.extend([PageBreak(), Paragraph("Cost-quality trade-off", styles["h1"])])
    story.append(Image(str(charts["pareto"]), width=210 * mm, height=107 * mm))
    story.append(
        Paragraph(
            "The x-axis is symmetric-log so the provider-free fixed default remains visible. Gold stars are ATSolver-family systems; cost and satisfaction are descriptive matched-population totals, not a formal inferential claim.",
            styles["note"],
        )
    )

    story.extend([PageBreak(), Paragraph("Provider and numerical cost", styles["h1"])])
    story.append(Image(str(charts["cost"]), width=250 * mm, height=101 * mm))
    story.append(
        Paragraph(
            "Provider calls, tokens, and charged trusted numerical lifecycle are separate accounting dimensions. No hidden fallback or unpriced provider call is converted into numerical cost.",
            styles["note"],
        )
    )

    story.extend([PageBreak(), Paragraph("Reliability and fail-closed behavior", styles["h1"])])
    story.append(Image(str(charts["reliability"]), width=250 * mm, height=101 * mm))
    story.append(
        Paragraph(
            "Invalid proposals include malformed, illegal, duplicate, or unaffordable proposals. Infrastructure failures and native crashes are reported separately from mathematical or search failure.",
            styles["note"],
        )
    )

    story.extend([PageBreak(), Paragraph("Resource, lifecycle, and deployment", styles["h1"])])
    story.append(Image(str(charts["resource"]), width=250 * mm, height=101 * mm))
    story.append(
        Paragraph(
            "The resource ratio uses Slurm cgroup-v2 memory.peak against the exact workload memory contract. The external scope includes the trusted controller, so the measurement is conservative.",
            styles["note"],
        )
    )

    story.extend([PageBreak(), Paragraph("Coverage of every evaluation category", styles["h1"])])
    story.append(
        Paragraph(
            "At least one representative metric is shown for each of the 11 registered categories. Values below pool all S/M/Q workloads; the main table retains regime-specific results.",
            styles["body"],
        )
    )
    story.append(_category_table(metrics, styles))
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Strongest ATSolver-family observed ranks", styles["h2"]))
    rank_data = [["Rank / 7", "Metric", "System", "Observed value"], *_atsolver_rank_table(metrics)]
    rank_table = Table(rank_data, colWidths=[25 * mm, 62 * mm, 58 * mm, 38 * mm])
    rank_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ALIGN", (0, 1), (0, -1), "CENTER"),
                ("ALIGN", (3, 1), (3, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GOLD]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCD4DB")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(rank_table)

    story.extend([PageBreak(), Paragraph("Provenance and interpretation", styles["h1"])])
    provenance = [
        ["Code provenance", f"GitHub main commit {commit}"],
        ["Run label", run_label],
        ["Population", "Current final benchmark execution view: S=450, M=140, Q=30"],
        ["Core systems", "Exactly seven current-code systems; no historical 8baselines artifacts"],
        ["Resource mode", "Formal memory enforcement and evidence via explicit Slurm external cgroup-v2 scope"],
        ["Campaign evidence tier", "Development, because the source formal protocol artifacts are draft/unsealed"],
        ["Completeness", "Expected 620 matched workloads per system and 4,340 total campaigns; enforced by SHARD_MANIFEST and COMPLETENESS_AUDIT"],
        ["Provider privacy", "API keys and response bodies are excluded from this PDF"],
    ]
    provenance_table = Table(provenance, colWidths=[46 * mm, 185 * mm])
    provenance_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                ("LEADING", (0, 0), (-1, -1), 11),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DE")),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(provenance_table)
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Interpretation boundary", styles["h2"]))
    story.append(
        Paragraph(
            "This document answers whether the current implementation runs and what the complete current-code systems produce under the staged QTM setup. "
            "It must not be cited as the final paper table until population/protocol artifacts are frozen, plans are sealed, and the same execution is repeated under the claim-bearing formal evidence tier.",
            styles["body"],
        )
    )

    document.build(
        story,
        onFirstPage=lambda canvas, doc: _page(canvas, doc, commit),
        onLaterPages=lambda canvas, doc: _page(canvas, doc, commit),
    )


def _primary_package_root(report_root: Path) -> Path | None:
    """Locate a generated four-contribution primary package."""

    for candidate in (report_root, report_root / "primary"):
        if (candidate / "PRIMARY_REPORT_INDEX.json").is_file():
            return candidate
    return None


def _verified_primary_index(primary_root: Path) -> dict[str, Any]:
    """Validate the report index and every copied artifact before rendering."""

    index_path = primary_root / "PRIMARY_REPORT_INDEX.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-primary-report-index-v2":
        raise ValueError("unsupported primary report index schema")
    observed_report_hash = payload.get("report_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "report_sha256"}
    if observed_report_hash != canonical_sha256(unsigned):
        raise ValueError("primary report index hash mismatch")
    for relative, expected in dict(payload.get("artifact_sha256s") or {}).items():
        path = primary_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"primary report artifact is missing: {path}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"primary report artifact hash mismatch: {path}")
    if len(payload.get("jobs") or []) != 8:
        raise ValueError("primary report must contain exactly eight claim-bearing jobs")
    return payload


def _primary_pdf_page(canvas, doc, commit: str) -> None:
    canvas.saveState()
    width, _height = landscape(A4)
    canvas.setStrokeColor(colors.HexColor("#D6DCE1"))
    canvas.line(14 * mm, 11 * mm, width - 14 * mm, 11 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor(GRAY))
    canvas.drawString(14 * mm, 7 * mm, f"ATSolver final paper study | commit {commit}")
    canvas.drawRightString(width - 14 * mm, 7 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _scaled_pdf_image(path: Path, *, max_width: float, max_height: float) -> Image:
    """Return a reportlab image fitted without changing its aspect ratio."""

    item = Image(str(path))
    scale = min(max_width / item.imageWidth, max_height / item.imageHeight)
    item.drawWidth = item.imageWidth * scale
    item.drawHeight = item.imageHeight * scale
    item.hAlign = "CENTER"
    return item


def build_primary_study_pdf(
    *,
    primary_root: Path,
    output: Path,
    commit: str,
    run_label: str,
) -> None:
    """Render C1--C5 without reanalysis."""

    index = _verified_primary_index(primary_root)
    styles = _styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output),
        pagesize=landscape(A4),
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=16 * mm,
        title="ATSolver Final Paper Study Evidence",
        author="ATSolver evaluation pipeline",
    )
    story = [
        Spacer(1, 8 * mm),
        Paragraph("ATSolver Final Paper Study Evidence", styles["title"]),
        Paragraph(
            "Five contributions, explicit denominators, failure accounting, and hash-bound release artifacts",
            styles["subtitle"],
        ),
        Paragraph(
            "This document renders measured artifacts only. A claim is supported, mixed, or unsupported according to the frozen paired estimand and interval; missing cells are never imputed.",
            styles["banner"],
        ),
    ]
    overview = [
        ["Run label", run_label, "Commit", commit],
        ["Study", str(index.get("study_id")), "Primary jobs", str(len(index["jobs"]))],
        ["Provider repetitions", ", ".join(map(str, index.get("provider_repetition_labels") or [])), "Bootstrap draws", str(index.get("bootstrap_samples"))],
        ["Population rule", "Per-protocol teacher-selected panel", "Provider", "GPT-5.6 Terra (frozen plan)"],
        ["Numerical authority", "Native HYPRE / SuperLU", "Resource authority", "Linux cgroup v2"],
    ]
    overview_table = Table(overview, colWidths=[35 * mm, 80 * mm, 38 * mm, 92 * mm])
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BLUE),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DE")),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([overview_table, Spacer(1, 5 * mm)])
    job_rows = [["Claim", "Job", "Evidence tier", "Ledger count"]]
    for job in index["jobs"]:
        job_rows.append(
            [
                str(job["claim"]),
                str(job["job_id"]),
                str(job["evidence_tier"]),
                str(len(job.get("ledgers") or [])),
            ]
        )
    job_table = Table(job_rows, colWidths=[72 * mm, 67 * mm, 78 * mm, 24 * mm], repeatRows=1)
    job_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(job_table)

    for job in index["jobs"]:
        pngs = [
            primary_root / relative
            for relative in job.get("figures") or []
            if str(relative).endswith(".png")
        ]
        if len(pngs) != 1:
            raise ValueError(f"primary job must expose exactly one PNG figure: {job['job_id']}")
        ledger_counts = []
        for relative in job.get("ledgers") or []:
            ledger = primary_root / relative
            ledger_counts.append(f"{ledger.name}: {len(_read_csv(ledger))} rows")
        story.extend(
            [
                PageBreak(),
                Paragraph(str(job["claim"]), styles["h1"]),
                Paragraph(
                    f"Job: {job['job_id']} | Evidence tier: {job['evidence_tier']}",
                    styles["subtitle"],
                ),
                _scaled_pdf_image(
                    pngs[0],
                    max_width=245 * mm,
                    max_height=106 * mm,
                ),
                Spacer(1, 2 * mm),
                Paragraph("; ".join(ledger_counts), styles["note"]),
                Paragraph(
                    f"Claim table: {job['latex_table']} | Effect sizes: {job['effect_sizes']} | Claim audit: {job['claim_matrix']}",
                    styles["note"],
                ),
            ]
        )
    story.extend(
        [
            PageBreak(),
            Paragraph("Interpretation and release boundary", styles["h1"]),
            Paragraph(
                "C1--C4 use all 35 research matrices. C3 crosses all 35 with its RAM, tolerance and fill grids. C5-M crosses all 35 operators with K=2, 8 and 32; C5-Q derives both sequence protocols from all 35 matrices. Development cases produce only dependent artifacts and never efficacy evidence.",
                styles["body"],
            ),
            Paragraph(
                "Contract satisfaction is intent-to-treat. Positive timing ratios are restricted to jointly satisfying pairs and must be read beside unconditional satisfaction. Correct STOP under a frozen no-route RAM cell is a decision-quality outcome, never a fabricated solver success.",
                styles["body"],
            ),
            Paragraph(
                "The source package is independently hash-verified before this PDF is built. The PDF is a visualization layer, not a replacement for CSV ledgers, frozen plans, completion markers, or postflight audits.",
                styles["body"],
            ),
        ]
    )
    document.build(
        story,
        onFirstPage=lambda canvas, doc: _primary_pdf_page(canvas, doc, commit),
        onLaterPages=lambda canvas, doc: _primary_pdf_page(canvas, doc, commit),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--failure-penalty-sec", type=float, default=180.0)
    args = parser.parse_args(argv)
    primary_root = _primary_package_root(args.aggregate_dir)
    if primary_root is not None:
        build_primary_study_pdf(
            primary_root=primary_root,
            output=args.output,
            commit=args.commit,
            run_label=args.run_label,
        )
    else:
        build_pdf(
            aggregate_dir=args.aggregate_dir,
            output=args.output,
            temp_dir=args.temp_dir,
            commit=args.commit,
            run_label=args.run_label,
            failure_penalty_sec=args.failure_penalty_sec,
        )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

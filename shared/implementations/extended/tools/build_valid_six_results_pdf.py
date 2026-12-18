#!/usr/bin/env python3
"""Build the audited six-system result PDF after excluding the invalid seeded run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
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

from build_confirmatory_final_results_pdf import _metric_registry_table


SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
)
EXCLUDED_SYSTEM = "best_of_n_seeded_atsolver"


def _load_components(project_root: Path):
    path = project_root / "scripts" / "build_final_results_pdf.py"
    spec = importlib.util.spec_from_file_location("atsolver_six_pdf_components", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load PDF components: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SYSTEMS = SYSTEMS
    module.OURS = {"atsolver"}
    module.BASELINES = tuple(system for system in SYSTEMS if system != "atsolver")
    module.CATEGORY_DEFINITIONS = tuple(
        (
            category,
            "Max observed cgroup peak (MiB)" if category == "Resource" else (
                "Median setup time (ms)" if category == "Lifecycle" else label
            ),
            "peak_rss_mib_max" if category == "Resource" else (
                "setup_ms_median" if category == "Lifecycle" else field
            ),
            "num" if category in {"Resource", "Lifecycle"} else kind,
            False if category in {"Resource", "Lifecycle"} else higher,
        )
        for category, label, field, kind, higher in module.CATEGORY_DEFINITIONS
    )
    return module


def _add_resource_lifecycle_metrics(
    metrics: dict, rows_by_system: dict[str, list[dict[str, str]]], components
) -> None:
    for system, all_rows in rows_by_system.items():
        for regime in (*components.REGIMES, "ALL"):
            rows = all_rows if regime == "ALL" else [
                row for row in all_rows if row.get("regime") == regime
            ]
            peak = max(
                (float(row.get("peak_rss_bytes") or 0.0) for row in rows),
                default=0.0,
            )
            setup = components._median(
                [components._float(row.get("setup_time_sec")) for row in rows]
            )
            metrics[(system, regime)]["peak_rss_mib_max"] = peak / (1024.0 * 1024.0)
            metrics[(system, regime)]["setup_ms_median"] = (
                1000.0 * float(setup) if setup is not None else None
            )


def _save_resource_plot(metrics: dict, path: Path, components) -> None:
    fields = (
        ("peak_rss_mib_max", "Max observed cgroup peak", "MiB"),
        ("setup_ms_median", "Median setup time", "ms"),
        ("workload_wall_sec_median", "Median workload wall time", "s"),
    )
    fig, axes = components.plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True)
    y = components.np.arange(len(SYSTEMS))
    bar_colors = [components.GOLD if system == "atsolver" else components.TEAL for system in SYSTEMS]
    for axis, (field, title, unit) in zip(axes, fields, strict=True):
        values = [float(metrics[(system, "ALL")][field] or 0.0) for system in SYSTEMS]
        axis.barh(y, values, color=bar_colors, alpha=0.88)
        axis.set_title(title, color=components.NAVY, fontsize=10, fontweight="bold")
        axis.set_xlabel(unit)
        axis.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        axis.set_yticks(y, [components.SHORT[system] for system in SYSTEMS])
        axis.invert_yaxis()
    fig.suptitle(
        "Resource, lifecycle, and deployment behavior",
        color=components.NAVY,
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    components.plt.close(fig)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_inputs(run_root: Path, components):
    result = run_root / "formal_results_valid_six"
    merged = result / "merged"
    post = result / "postprocessed"
    comparison_dir = result / "final_core_comparison"
    audit_path = merged / "COMPLETENESS_AUDIT.json"
    comparison_path = comparison_dir / "final_core_comparison.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "passed"
        or int(audit.get("system_count", -1)) != len(SYSTEMS)
        or int(audit.get("total_campaign_count", -1)) != len(SYSTEMS) * 628
        or int(audit.get("expected_campaign_count", -1)) != len(SYSTEMS) * 628
        or tuple(audit.get("selected_systems") or ()) != SYSTEMS
        or audit.get("excluded_systems") != [EXCLUDED_SYSTEM]
    ):
        raise ValueError("audited 6 x 628 completeness scope did not pass")
    if (
        comparison.get("status") != "complete"
        or comparison.get("analysis_scope") != "system_subset"
        or int(comparison.get("matched_unit_count", -1)) != 628
        or tuple(comparison.get("systems") or ()) != SYSTEMS
    ):
        raise ValueError("comparison is not the exact valid-six 628-unit result")

    rows_by_system: dict[str, list[dict[str, str]]] = {}
    postflight_hashes: dict[str, str] = {}
    postflight_statuses: dict[str, str] = {}
    postflight_worker_failure_counts: dict[str, int] = {}
    for system in SYSTEMS:
        aggregate = post / system / "aggregate"
        rows = components._read_csv(aggregate / "private_run_metrics.csv")
        if len(rows) != 628:
            raise ValueError(f"{system} has {len(rows)} rows, expected 628")
        postflight_path = post / system / "POSTFLIGHT_AUDIT.json"
        postflight = json.loads(postflight_path.read_text(encoding="utf-8"))
        failed_checks = [
            check for check in postflight.get("checks") or [] if not bool(check.get("passed"))
        ]
        if postflight.get("status") == "passed":
            worker_failure_count = 0
        elif (
            postflight.get("status") == "failed"
            and failed_checks
            and {str(check.get("name")) for check in failed_checks} == {"campaign_semantics"}
        ):
            labels = [
                str(label)
                for check in failed_checks
                for label in (check.get("detail") or [])
            ]
            if not labels or any(":worker_error:" not in label for label in labels):
                raise ValueError(f"unsupported postflight failure class: {system}")
            worker_failure_count = len(labels)
        else:
            raise ValueError(f"postflight has a non-descriptive-analysis failure: {system}")
        rows_by_system[system] = rows
        postflight_hashes[system] = _sha256_file(postflight_path)
        postflight_statuses[system] = str(postflight["status"])
        postflight_worker_failure_counts[system] = worker_failure_count

    analysis_patch_path = post / "atsolver" / "ANALYSIS_PATCH.json"
    analysis_patch = json.loads(analysis_patch_path.read_text(encoding="utf-8"))
    if (
        analysis_patch.get("schema_version") != "atsolver-analysis-patch-v1"
        or analysis_patch.get("scope") != "paired_comparison_budget_accounting_only"
        or analysis_patch.get("experiment_outputs_modified") is not False
    ):
        raise ValueError("ATSolver analysis patch provenance is invalid")

    registry_path = post / SYSTEMS[0] / "aggregate" / "formal_metric_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if int(registry.get("metric_count", -1)) != 56 or len(registry.get("metrics") or []) != 56:
        raise ValueError("formal metric registry is not the canonical 56-metric registry")
    registered_categories = {str(row["category"]) for row in registry["metrics"]}
    selected_categories = {
        category.lower().replace(" ", "_")
        for category, _label, _field, _kind, _higher in components.CATEGORY_DEFINITIONS
    }
    if registered_categories != selected_categories:
        raise ValueError("representative report table does not cover every metric category")
    return rows_by_system, {
        "audit": audit,
        "audit_path": audit_path,
        "comparison": comparison,
        "comparison_path": comparison_path,
        "registry": registry,
        "registry_path": registry_path,
        "postflight_hashes": postflight_hashes,
        "postflight_statuses": postflight_statuses,
        "postflight_worker_failure_counts": postflight_worker_failure_counts,
        "analysis_patch": analysis_patch,
        "analysis_patch_path": analysis_patch_path,
    }


def _category_table(metrics: dict, components) -> Table:
    data = [["Metric category", "Selected metric", "Direction", "Best baseline", "ATSolver"]]
    for category, label, field, kind, higher in components.CATEGORY_DEFINITIONS:
        observed = [
            (system, metrics[(system, "ALL")][field])
            for system in components.BASELINES
            if metrics[(system, "ALL")][field] is not None
        ]
        best_system, best_value = (
            (max(observed, key=lambda item: item[1]) if higher else min(observed, key=lambda item: item[1]))
            if observed
            else ("", None)
        )
        data.append([
            category,
            label,
            "Higher" if higher else "Lower",
            f"{components.SHORT.get(best_system, 'n/a')}: {components._fmt(best_value, kind)}",
            components._fmt(metrics[("atsolver", "ALL")][field], kind),
        ])
    table = Table(data, colWidths=[35 * mm, 58 * mm, 24 * mm, 50 * mm, 36 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("LEADING", (0, 0), (-1, -1), 8.8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (2, 1), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F6F7")]),
        ("BACKGROUND", (4, 1), (4, -1), colors.HexColor("#FFF2D8")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9D0D6")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def _page(canvas, doc, *, commit: str, runtime_sha: str) -> None:
    canvas.saveState()
    width, _ = landscape(A4)
    canvas.setStrokeColor(colors.HexColor("#D6DCE1"))
    canvas.line(14 * mm, 11 * mm, width - 14 * mm, 11 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#6A7785"))
    canvas.drawString(
        14 * mm,
        7 * mm,
        f"ATSolver valid-six analysis | main {commit[:12]} | runtime {runtime_sha[:12]}",
    )
    canvas.drawRightString(width - 14 * mm, 7 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(
    *, project_root: Path, run_root: Path, output: Path, temp_dir: Path, commit: str, run_label: str
) -> None:
    components = _load_components(project_root)
    rows_by_system, metadata = _read_inputs(run_root, components)
    metrics = components._all_metrics(rows_by_system, penalty=180.0)
    _add_resource_lifecycle_metrics(metrics, rows_by_system, components)
    temp_dir.mkdir(parents=True, exist_ok=True)
    charts = {
        "quality": temp_dir / "quality-by-regime.png",
        "pareto": temp_dir / "cost-quality-pareto.png",
        "cost": temp_dir / "cost-decomposition.png",
        "reliability": temp_dir / "reliability.png",
        "resource": temp_dir / "resource-lifecycle.png",
    }
    components._save_quality_plot(metrics, charts["quality"])
    components._save_pareto_plot(metrics, charts["pareto"])
    components._save_cost_plot(metrics, charts["cost"])
    components._save_reliability_plot(metrics, charts["reliability"])
    _save_resource_plot(metrics, charts["resource"], components)

    styles = components._styles()
    runtime_sha = str(metadata["audit"]["protocol_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=landscape(A4),
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=16 * mm,
        title="ATSolver Valid-Six Benchmark Analysis",
        author="ATSolver formal evaluation pipeline",
    )

    ats = metrics[("atsolver", "ALL")]
    best_baseline_system = max(
        components.BASELINES,
        key=lambda system: metrics[(system, "ALL")]["satisfaction_rate"] or 0.0,
    )
    best_baseline = metrics[(best_baseline_system, "ALL")]
    sat_gain = 100.0 * float(ats["satisfaction_rate"] or 0.0) - 100.0 * float(best_baseline["satisfaction_rate"] or 0.0)
    total_cost = sum(float(row.get("provider_cost_usd") or 0.0) for row in rows_by_system["atsolver"])

    story = [Spacer(1, 7 * mm)]
    story.append(Paragraph("ATSolver Completed Six-System Benchmark Analysis", styles["title"]))
    story.append(Paragraph(
        "Frozen S/M/Q population, five current-code baselines, ATSolver, all 56 canonical metrics, and fresh-worker Slurm retiming",
        styles["subtitle"],
    ))
    failed_postflight = [
        system
        for system, status in metadata["postflight_statuses"].items()
        if status != "passed"
    ]
    worker_failure_total = sum(metadata["postflight_worker_failure_counts"].values())
    story.append(Paragraph(
        f"DESCRIPTIVE INTERIM RESULT - exact 6 x 628 campaign union. {len(failed_postflight)} included systems contain formal worker timeout/OOM outcomes; they remain intent-to-treat failures in every metric, so this is not labeled a fully postflight-passed confirmatory result. The protocol-mismatched seeded ATSolver run is excluded completely.",
        styles["banner"],
    ))
    overview = [
        ["Run", run_label, "GitHub main", commit],
        ["Population", "628 contracts (S=454, M=140, Q=34)", "Systems", "6 valid: 5 baselines + ATSolver"],
        ["Campaigns", "3,768 exact matched units", "Metrics", "56 estimands in 11 categories"],
        ["Resource evidence", "Linux Slurm external cgroup v2", "Retiming", "7 fresh workers / selected incumbent"],
        ["Provider", "MiniMax-M2.7 for live systems", "Numerics", "Pinned HYPRE 3.1.0 + SuperLU 7.0.0"],
        ["Postflight", f"{len(SYSTEMS) - len(failed_postflight)} passed; {len(failed_postflight)} campaign-semantics failures", "Analysis patch", "Matched-unit H_i budget accounting only"],
    ]
    overview_table = Table(overview, colWidths=[29 * mm, 78 * mm, 34 * mm, 103 * mm])
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF1F7")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EAF1F7")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DE")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([overview_table, Spacer(1, 4 * mm)])
    story.append(Paragraph("Headline result", styles["h2"]))
    story.append(Paragraph(
        f"Descriptively, ATSolver satisfaction is {100.0 * float(ats['satisfaction_rate'] or 0.0):.2f}% versus {100.0 * float(best_baseline['satisfaction_rate'] or 0.0):.2f}% for the strongest baseline ({components.LABELS[best_baseline_system]}), a {sat_gain:+.2f} percentage-point difference. ATSolver median failure-penalized TTFS is {float(ats['ttfs_penalized_sec'] or 0.0):.3f} s and its total observed provider cost across 628 workloads is ${total_cost:.4f}. Formal worker failures are retained as failures, never dropped or imputed as successes.",
        styles["body"],
    ))

    story.extend([PageBreak(), Paragraph("Main results table", styles["h1"])])
    story.append(Paragraph(
        "Bold cells are the best observed values within each regime and metric, including ties. The ATSolver row is gold. TTFS uses the frozen 180 s failure penalty.",
        styles["note"],
    ))
    for regime in components.REGIMES:
        story.append(Paragraph(f"Regime {regime}", styles["h2"]))
        story.append(components._main_table(metrics, regime, styles))
        story.append(Spacer(1, 1.5 * mm))

    chart_pages = (
        ("Quality and search behavior", "quality", "Satisfaction, weighted coverage, and Top-1 success are shown for S, M, and Q."),
        ("Cost-quality trade-off", "pareto", "Provider-free fixed default remains visible on the symmetric-log cost axis; the gold star is ATSolver."),
        ("Provider and numerical cost", "cost", "Provider calls, tokens, and charged trusted numerical lifecycle remain separate accounting dimensions."),
        ("Reliability and fail-closed behavior", "reliability", "Invalid proposals, infrastructure failures, and native crashes are reported separately."),
        ("Resource, lifecycle, and deployment", "resource", "Observed cgroup-v2 peak memory, setup time, and workload wall time are reported as separate resource/lifecycle dimensions."),
    )
    for title, key, note in chart_pages:
        story.extend([PageBreak(), Paragraph(title, styles["h1"])])
        story.append(Image(str(charts[key]), width=250 * mm, height=101 * mm))
        story.append(Paragraph(note, styles["note"]))

    story.extend([PageBreak(), Paragraph("Every metric category plus ATSolver's strongest results", styles["h1"])])
    story.append(Paragraph(
        "At least one representative metric from every registered category is shown below. The rank table selects ATSolver's strongest observed rankings; the complete 56-metric registry follows.",
        styles["body"],
    ))
    story.append(_category_table(metrics, components))
    story.append(Spacer(1, 4 * mm))
    rank_data = [["Rank / 6", "Metric", "System", "Observed value"], *components._atsolver_rank_table(metrics)]
    rank_table = Table(rank_data, colWidths=[25 * mm, 62 * mm, 58 * mm, 38 * mm])
    rank_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#187C7B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (3, 1), (3, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFF2D8")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCD4DB")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(rank_table)

    story.extend([PageBreak(), Paragraph("Canonical 56-metric registry", styles["h1"])])
    story.append(Paragraph(
        "All 56 prespecified metrics were emitted for every included system. The appendix records category, evidence role, aggregation, and source fields; heterogeneous metrics are not collapsed into one invented score.",
        styles["body"],
    ))
    story.append(_metric_registry_table(metadata["registry"], styles))

    story.extend([PageBreak(), Paragraph("Provenance, validity boundary, and next step", styles["h1"])])
    provenance = [
        ["Code", f"GitHub main {commit}; runtime snapshot {runtime_sha}"],
        ["Run label", run_label],
        ["Completeness", f"passed 6 x 628 exact union; SHA-256 {_sha256_file(metadata['audit_path'])}"],
        ["Comparison", f"complete 628-unit match; SHA-256 {_sha256_file(metadata['comparison_path'])}"],
        ["Postflight", f"passed: {len(SYSTEMS) - len(failed_postflight)}; failed only campaign_semantics: {len(failed_postflight)} systems / {worker_failure_total} worker-error rows"],
        ["Affected systems", ", ".join(failed_postflight) if failed_postflight else "none"],
        ["Analysis patch", f"case-specific H_i budgets compared per matched unit; SHA-256 {_sha256_file(metadata['analysis_patch_path'])}"],
        ["Excluded", "Best-of-N + ATSolver partial run; provider-visible initializer was not protocol-equivalent, so none of its rows are included"],
        ["Interpretation", "descriptive completed-run analysis; affected worker failures and the corrected seeded ATSolver experiment must be rerun before a fully confirmatory seven-system claim"],
    ]
    provenance = [
        [label, Paragraph(str(value), styles["body"])]
        for label, value in provenance
    ]
    provenance_table = Table(provenance, colWidths=[43 * mm, 190 * mm])
    provenance_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF1F7")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5DE")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3E8")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(provenance_table)

    doc.build(
        story,
        onFirstPage=lambda canvas, document: _page(canvas, document, commit=commit, runtime_sha=runtime_sha),
        onLaterPages=lambda canvas, document: _page(canvas, document, commit=commit, runtime_sha=runtime_sha),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run-label", required=True)
    args = parser.parse_args(argv)
    build_report(
        project_root=args.project_root.resolve(),
        run_root=args.run_root.resolve(),
        output=args.output.resolve(),
        temp_dir=args.temp_dir.resolve(),
        commit=args.commit,
        run_label=args.run_label,
    )
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

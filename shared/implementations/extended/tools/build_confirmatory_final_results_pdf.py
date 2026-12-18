#!/usr/bin/env python3
"""Build the 628-case frozen seven-system result PDF and metric appendix."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)


def _load_components(project_root: Path):
    path = project_root / "scripts" / "build_final_results_pdf.py"
    spec = importlib.util.spec_from_file_location("atsolver_pdf_components", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load PDF components: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_inputs(run_root: Path, components) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    result_root = run_root / "formal_results"
    merged = result_root / "merged"
    post = result_root / "postprocessed"
    comparison_dir = result_root / "final_core_comparison"
    audit_path = merged / "COMPLETENESS_AUDIT.json"
    comparison_path = comparison_dir / "final_core_comparison.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "passed"
        or int(audit.get("system_count", -1)) != 7
        or int(audit.get("total_campaign_count", -1)) != 4396
        or int(audit.get("expected_campaign_count", -1)) != 4396
    ):
        raise ValueError("formal 7 x 628 completeness audit did not pass")
    observed_systems = tuple(str(value) for value in comparison.get("systems") or ())
    if (
        comparison.get("status") != "complete"
        or int(comparison.get("matched_unit_count", -1)) != 628
        or set(observed_systems) != set(SYSTEMS)
    ):
        raise ValueError("comparison is not the exact seven-system 628-unit result")

    rows_by_system: dict[str, list[dict[str, str]]] = {}
    postflight_hashes = {}
    for system in SYSTEMS:
        aggregate = post / system / "aggregate"
        rows = components._read_csv(aggregate / "private_run_metrics.csv")
        if len(rows) != 628:
            raise ValueError(f"{system} has {len(rows)} rows, expected 628")
        postflight_path = post / system / "POSTFLIGHT_AUDIT.json"
        postflight = json.loads(postflight_path.read_text(encoding="utf-8"))
        if postflight.get("status") != "passed":
            raise ValueError(f"postflight did not pass: {system}")
        rows_by_system[system] = rows
        postflight_hashes[system] = _sha256_file(postflight_path)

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
        raise ValueError("representative PDF table does not cover every metric category")
    metadata = {
        "audit": audit,
        "audit_path": audit_path,
        "comparison": comparison,
        "comparison_path": comparison_path,
        "registry": registry,
        "registry_path": registry_path,
        "postflight_hashes": postflight_hashes,
    }
    return rows_by_system, metadata


def _metric_registry_table(registry: dict[str, Any], styles) -> LongTable:
    data = [["#", "Category", "Metric ID", "Evidence role", "Aggregation", "Source fields"]]
    for index, row in enumerate(registry["metrics"], start=1):
        data.append(
            [
                str(index),
                str(row["category"]).replace("_", " ").title(),
                Paragraph(str(row["metric_id"]), styles["note"]),
                Paragraph(str(row["evidence_role"]), styles["note"]),
                Paragraph(str(row["aggregation"]), styles["note"]),
                Paragraph(", ".join(str(value) for value in row["fields"]), styles["note"]),
            ]
        )
    table = LongTable(
        data,
        colWidths=[9 * mm, 27 * mm, 48 * mm, 39 * mm, 47 * mm, 79 * mm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.6),
                ("LEADING", (0, 0), (-1, -1), 8.0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 1), (0, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F6F7")]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.2, colors.HexColor("#D6DCE1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _page(canvas, doc, *, commit: str, runtime_sha: str) -> None:
    canvas.saveState()
    width, _ = landscape(A4)
    canvas.setStrokeColor(colors.HexColor("#D6DCE1"))
    canvas.line(14 * mm, 11 * mm, width - 14 * mm, 11 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#6A7785"))
    canvas.drawString(14 * mm, 7 * mm, f"ATSolver frozen seven-system results | main {commit[:12]} | runtime {runtime_sha[:12]}")
    canvas.drawRightString(width - 14 * mm, 7 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report(
    *, project_root: Path, run_root: Path, output: Path, temp_dir: Path, commit: str, run_label: str
) -> None:
    components = _load_components(project_root)
    rows_by_system, metadata = _read_inputs(run_root, components)
    metrics = components._all_metrics(rows_by_system, penalty=180.0)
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
    components._save_resource_plot(metrics, charts["resource"])
    styles = components._styles()
    runtime_sha = str(metadata["audit"]["protocol_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=landscape(A4), leftMargin=14 * mm, rightMargin=14 * mm,
        topMargin=13 * mm, bottomMargin=16 * mm,
        title="ATSolver Frozen Seven-System Benchmark Results",
        author="ATSolver formal evaluation pipeline",
    )
    story = [Spacer(1, 8 * mm)]
    story.append(Paragraph("ATSolver Frozen Seven-System Benchmark Results", styles["title"]))
    story.append(
        Paragraph(
            "Current GitHub main, frozen S/M/Q confirmatory population, five current-code baselines, two ATSolver systems, all 56 canonical metrics",
            styles["subtitle"],
        )
    )
    story.append(
        Paragraph(
            "FORMAL RESULT BUNDLE - exact 7 x 628 campaign union, selected-incumbent seven-repeat fresh-worker retiming, 10,000-resample analysis, and passed per-system postflight audits.",
            styles["banner"],
        )
    )
    overview = [
        ["Run", run_label, "GitHub main", commit],
        ["Population", "628 contracts (S=454, M=140, Q=34)", "Systems", "7 total: 5 baselines + 2 ATSolver systems"],
        ["Campaigns", "4,396 exact matched system-workload units", "Metrics", "56 canonical estimands in 11 categories"],
        ["Resource evidence", "Linux Slurm external cgroup v2", "Retiming", "7 fresh workers per online-selected incumbent"],
        ["Provider", "MiniMax-M2.7 for live systems", "Numerics", "Pinned serial HYPRE 3.1.0 and SuperLU 7.0.0"],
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
    story.append(Paragraph("Scope", styles["h2"]))
    story.append(Paragraph(
        "Included: Fixed default; Direct LLM single and Best-of-N; Expert-guided LLM single and Best-of-N; ATSolver; Best-of-N + ATSolver. Excluded: ablations, sensitivity sweeps, mechanism studies, RAG, historical 8baselines artifacts, and the post-hoc 620-contract view.",
        styles["body"],
    ))

    story.extend([PageBreak(), Paragraph("Main results table", styles["h1"])])
    story.append(Paragraph(
        "Bold cells are best observed values within each regime and column, including ties. Gold rows are the two ATSolver-family systems. TTFS is penalized at the frozen 180 s failure value.",
        styles["note"],
    ))
    for regime in components.REGIMES:
        story.append(Paragraph(f"Regime {regime}", styles["h2"]))
        story.append(components._main_table(metrics, regime, styles))
        story.append(Spacer(1, 1.5 * mm))

    chart_pages = (
        ("Quality and search behavior", "quality", "Satisfaction, weighted coverage, and Top-1 success are shown simultaneously for S, M, and Q."),
        ("Cost-quality trade-off", "pareto", "Provider-free fixed default remains visible on the symmetric-log cost axis; gold stars identify ATSolver-family systems."),
        ("Provider and numerical cost", "cost", "Provider calls, tokens, and charged trusted numerical lifecycle remain separate accounting dimensions."),
        ("Reliability and fail-closed behavior", "reliability", "Invalid proposals, infrastructure failures, and native crashes are reported separately."),
        ("Resource, lifecycle, and deployment", "resource", "Resource ratios use Slurm cgroup-v2 memory.peak against each exact workload contract."),
    )
    for title, key, note in chart_pages:
        story.extend([PageBreak(), Paragraph(title, styles["h1"])])
        story.append(Image(str(charts[key]), width=250 * mm, height=101 * mm))
        story.append(Paragraph(note, styles["note"]))

    story.extend([PageBreak(), Paragraph("Every metric category plus strongest ATSolver results", styles["h1"])])
    story.append(Paragraph(
        "The table includes at least one representative metric from each of the 11 registered categories. The rank table then selects the strongest observed ATSolver-family rankings without hiding the baseline comparator.",
        styles["body"],
    ))
    story.append(components._category_table(metrics, styles))
    story.append(Spacer(1, 4 * mm))
    rank_data = [["Rank / 7", "Metric", "System", "Observed value"], *components._atsolver_rank_table(metrics)]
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
        "All 56 prespecified metrics were emitted from each system aggregate. This appendix records their category, evidence role, aggregation rule, and source fields; heterogeneous metrics are not collapsed into one invented score.",
        styles["body"],
    ))
    story.append(_metric_registry_table(metadata["registry"], styles))

    story.extend([PageBreak(), Paragraph("Provenance and audit boundary", styles["h1"])])
    provenance = [
        ["Code", f"GitHub main {commit}; runtime snapshot {runtime_sha}"],
        ["Run label", run_label],
        ["Completeness", f"passed; SHA-256 {_sha256_file(metadata['audit_path'])}"],
        ["Comparison", f"complete; SHA-256 {_sha256_file(metadata['comparison_path'])}"],
        ["Postflight", "all seven systems passed; individual file hashes retained in the result bundle"],
        ["Provider privacy", "API key and private response bodies are excluded from this PDF"],
        ["Interpretation", "core seven-system frozen confirmatory execution only; no ablation, sensitivity, RAG, or historical pooling"],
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
        project_root=args.project_root.resolve(), run_root=args.run_root.resolve(),
        output=args.output.resolve(), temp_dir=args.temp_dir.resolve(),
        commit=args.commit, run_label=args.run_label,
    )
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import load_matrix_registry
from agentic_solver.matrix_cases.suitesparse_subset import (
    build_suitesparse_download_plan,
    load_suitesparse_subset_manifest,
    validate_suitesparse_subset_manifest,
)
from agentic_solver.tracing.redaction import redact_value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate SuiteSparse subset manifest and write a download/freeze plan.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest_path = Path(args.manifest) if args.manifest else None
    manifest = load_suitesparse_subset_manifest(manifest_path)
    registry = load_matrix_registry()
    issues = validate_suitesparse_subset_manifest(manifest, registry)
    plans, summary = build_suitesparse_download_plan(manifest, registry)

    output_dir = Path(args.output) if args.output else get_project_paths().outputs_dir / "registry" / "suitesparse_subset_plan"
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "suitesparse_subset_plan.json"
    summary_path = output_dir / "suitesparse_subset_summary.json"
    report_path = output_dir / "suitesparse_subset_plan.md"

    plan_payload = {
        "issues": issues,
        "manifest": manifest.model_dump(mode="json"),
        "plans": [plan.model_dump(mode="json") for plan in plans],
        "summary": summary.model_dump(mode="json"),
    }
    plan_path.write_text(json.dumps(redact_value(plan_payload), indent=2, sort_keys=True), encoding="utf-8")
    summary_path.write_text(
        json.dumps(redact_value(summary.model_dump(mode="json")), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report_path.write_text(_plan_markdown(manifest.subset_id, issues, plans, summary), encoding="utf-8")

    result = {
        "subset_id": manifest.subset_id,
        "issues": issues,
        "plan": str(plan_path),
        "summary": str(summary_path),
        "report": str(report_path),
        "summary_record": summary.model_dump(mode="json"),
    }
    print(json.dumps(redact_value(result), indent=2, sort_keys=True))
    return 0 if not issues else 1


def _plan_markdown(subset_id, issues, plans, summary) -> str:
    lines = [
        f"# SuiteSparse Subset Plan: {subset_id}",
        "",
        f"- candidates: {summary.candidate_count}",
        f"- ready: {summary.ready_count}",
        f"- download required: {summary.download_required_count}",
        f"- freeze checksum required: {summary.freeze_checksum_required_count}",
        f"- checksum mismatch: {summary.checksum_mismatch_count}",
        f"- registry missing: {summary.registry_missing_count}",
        "",
        "## Issues",
    ]
    if issues:
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("- none")

    lines.extend(["", "## Candidate Plan"])
    for plan in plans:
        lines.append(
            "- "
            f"{plan.matrix_id}: split={plan.planned_split}, action={plan.action}, "
            f"cached={plan.cached}, fixed_sha256={plan.has_fixed_sha256}, source={plan.source_url}"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())

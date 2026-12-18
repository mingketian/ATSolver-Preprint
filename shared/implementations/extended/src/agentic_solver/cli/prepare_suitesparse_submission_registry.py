from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_solver.matrix_cases.registry import load_matrix_registry, write_matrix_registry
from agentic_solver.matrix_cases.suitesparse_selection import (
    build_submission_registry_candidate,
    freeze_cached_submission_registry,
    load_selection_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or freeze a SuiteSparse submission registry candidate without mutating the active registry."
    )
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--base-registry", type=Path, default=None)
    parser.add_argument("--output-registry", type=Path, required=True)
    parser.add_argument("--freeze-cached", action="store_true")
    parser.add_argument("--freeze-report", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_selection_manifest(args.selection_manifest)
    base_registry = load_matrix_registry(args.base_registry)
    candidate_registry = build_submission_registry_candidate(manifest, base_registry)
    report = None
    output_registry = candidate_registry
    if args.freeze_cached:
        output_registry, report = freeze_cached_submission_registry(
            manifest,
            args.selection_manifest,
            candidate_registry,
        )
    write_matrix_registry(output_registry, args.output_registry)

    if report is not None:
        report_path = args.freeze_report or args.output_registry.with_suffix(".freeze_report.json")
        report_path.write_text(
            json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        report_path = None
    print(
        json.dumps(
            {
                "output_registry": str(args.output_registry),
                "freeze_report": str(report_path) if report_path else None,
                "selected_candidate_count": len(manifest.candidates),
                "formal_submission_required_count": sum(
                    1 for entry in output_registry.entries if entry.formal_submission_required
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

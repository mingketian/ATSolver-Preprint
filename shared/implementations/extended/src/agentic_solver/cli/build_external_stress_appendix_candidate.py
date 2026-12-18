"""Build the outcome-blind external lifecycle stress-test appendix candidate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agentic_solver.matrix_cases.registry import MatrixRegistry, compute_sha256, write_matrix_registry
from agentic_solver.matrix_cases.suitesparse_selection import (
    build_external_stress_candidate_manifest,
    build_submission_registry_candidate,
    load_selection_manifest,
    write_submission_candidate_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-selection-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=None)
    args = parser.parse_args(argv)

    main_manifest = load_selection_manifest(args.main_selection_manifest)
    appendix_manifest = build_external_stress_candidate_manifest(
        excluded_manifest=main_manifest,
        snapshot_path=args.snapshot,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = write_submission_candidate_manifest(
        appendix_manifest,
        args.output_dir / "external_stress_selection.candidate.json",
    )
    registry = build_submission_registry_candidate(
        appendix_manifest,
        MatrixRegistry(registry_id="external-lifecycle-stress-appendix-v1", entries=[]),
        selection_manifest_sha256=compute_sha256(manifest_path),
    )
    registry_path = write_matrix_registry(
        registry,
        args.output_dir / "external_stress_registry.candidate.json",
    )
    structure_counts = Counter(item.structure_label for item in appendix_manifest.candidates)
    payload = {
        "status": "candidate_not_frozen",
        "main_protocol_modified": False,
        "selection_manifest": str(manifest_path),
        "selection_manifest_sha256": compute_sha256(manifest_path),
        "registry": str(registry_path),
        "candidate_count": len(appendix_manifest.candidates),
        "domain_count": len({item.stratum for item in appendix_manifest.candidates}),
        "structure_counts": dict(sorted(structure_counts.items())),
        "n_range": [
            min(item.n_rows for item in appendix_manifest.candidates),
            max(item.n_rows for item in appendix_manifest.candidates),
        ],
        "numerical_nnz_range": [
            min(item.numerical_nnz for item in appendix_manifest.candidates),
            max(item.numerical_nnz for item in appendix_manifest.candidates),
        ],
        "next_gate": (
            "After the frozen main campaign completes: download, checksum, freeze the appendix registry, "
            "then build and freeze a separate appendix campaign plan before provider execution."
        ),
    }
    summary_path = args.output_dir / "external_stress_candidate_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({**payload, "summary": str(summary_path)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

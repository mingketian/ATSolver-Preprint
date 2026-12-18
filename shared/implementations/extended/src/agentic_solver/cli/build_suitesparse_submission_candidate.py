from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_solver.matrix_cases.suitesparse_selection import (
    build_submission_candidate_manifest,
    write_submission_candidate_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a deterministic SuiteSparse submission candidate manifest from a fixed statistics snapshot."
    )
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = build_submission_candidate_manifest(args.snapshot)
    path = write_submission_candidate_manifest(manifest, args.output)
    print(
        json.dumps(
            {
                "manifest": str(path),
                "manifest_id": manifest.manifest_id,
                "snapshot_sha256": manifest.snapshot_sha256,
                "candidate_count": len(manifest.candidates),
                "status": manifest.status,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

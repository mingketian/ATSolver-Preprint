"""Build the frozen legacy-167 inventory and complete metric crosswalk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.legacy_compatibility import (
    write_legacy_compatibility_assets,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--legacy-summary", type=Path)
    parser.add_argument("--legacy-artifact-dir", type=Path)
    args = parser.parse_args(argv)
    hashes = write_legacy_compatibility_assets(
        output_dir=args.output_dir,
        legacy_summary_path=args.legacy_summary,
        legacy_artifact_dir=args.legacy_artifact_dir,
    )
    print(json.dumps(hashes, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

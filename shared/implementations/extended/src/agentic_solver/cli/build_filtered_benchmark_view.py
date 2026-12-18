"""Build a transparent hash-bound subset of an existing unified benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.benchmark_catalog import build_filtered_benchmark_view


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    source = json.loads(args.source_dataset.read_text(encoding="utf-8"))
    selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    payload = build_filtered_benchmark_view(
        source_dataset=source,
        exclusion_records=list(selection["exclusions"]),
        benchmark_id=str(selection["benchmark_id"]),
        selection_provenance={
            key: value for key, value in selection.items() if key != "exclusions"
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

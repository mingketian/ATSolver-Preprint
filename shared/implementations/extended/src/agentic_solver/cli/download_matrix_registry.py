from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import download_registry_entry, load_matrix_registry
from agentic_solver.tracing.redaction import redact_value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optionally download matrix registry entries into the local cache.")
    parser.add_argument("--registry", default=None, help="Optional path to matrix_registry.json.")
    parser.add_argument("--matrix-id", action="append", default=[], help="Matrix id to download. Can be repeated.")
    parser.add_argument("--all", action="store_true", help="Select every registry entry with download_required=true.")
    parser.add_argument("--allow-network", action="store_true", help="Actually perform network downloads.")
    parser.add_argument("--force", action="store_true", help="Redownload even if the local cache is already valid.")
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--output", default=None, help="Optional JSON output path for download results.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry = load_matrix_registry(Path(args.registry) if args.registry else None)
    selected_ids = set(args.matrix_id)
    if args.all:
        selected_ids.update(entry.matrix_id for entry in registry.entries if entry.download_required)
    if not selected_ids:
        selected_ids.update(entry.matrix_id for entry in registry.entries if entry.download_required)

    entries = [entry for entry in registry.entries if entry.matrix_id in selected_ids]
    missing_ids = sorted(selected_ids.difference(entry.matrix_id for entry in entries))
    results = [
        download_registry_entry(
            entry,
            allow_network=args.allow_network,
            force=args.force,
            timeout_sec=args.timeout_sec,
        )
        for entry in entries
    ]
    result = {
        "allow_network": args.allow_network,
        "missing_ids": missing_ids,
        "result_count": len(results),
        "results": [item.model_dump(mode="json") for item in results],
    }
    output_path = Path(args.output) if args.output else get_project_paths().outputs_dir / "registry" / "matrix_download_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(redact_value(result), indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(redact_value({**result, "output": str(output_path)}), indent=2, sort_keys=True))
    failed = bool(missing_ids) or any(item.status in {"checksum_mismatch", "error"} for item in results)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

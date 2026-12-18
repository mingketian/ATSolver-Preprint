from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import (
    list_cache_statuses,
    load_matrix_registry,
    validate_matrix_registry,
)
from agentic_solver.tracing.redaction import redact_value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate matrix registry metadata and local cache checksums.")
    parser.add_argument("--registry", default=None, help="Optional path to matrix_registry.json.")
    parser.add_argument("--output", default=None, help="Optional JSON output path for registry cache status.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry_path = Path(args.registry) if args.registry else None
    registry = load_matrix_registry(registry_path)
    metadata_issues = validate_matrix_registry(registry)
    statuses = list_cache_statuses(registry)
    required_statuses = [
        status
        for status in statuses
        if not status.download_required
    ]
    cache_ok = all(status.exists and status.checksum_ok for status in required_statuses)
    result = {
        "registry_id": registry.registry_id,
        "entry_count": len(registry.entries),
        "metadata_issues": metadata_issues,
        "required_cached_count": len(required_statuses),
        "required_cache_ok": cache_ok,
        "statuses": [status.model_dump(mode="json") for status in statuses],
    }

    output_path = Path(args.output) if args.output else get_project_paths().outputs_dir / "registry" / "matrix_registry_status.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(redact_value(result), indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(redact_value({**result, "output": str(output_path)}), indent=2, sort_keys=True))
    return 0 if not metadata_issues and cache_ok else 1


if __name__ == "__main__":
    sys.exit(main())

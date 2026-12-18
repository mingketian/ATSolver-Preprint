"""Materialize and fingerprint a formal population candidate for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.population import build_population_candidate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="formal_complete_167_protocol")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--matrix-registry", type=Path, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    output = args.output or root / "configs" / "formal_protocol" / "population_manifest.candidate.json"
    payload = build_population_candidate(
        suite=args.suite,
        repo_root=root,
        matrix_registry_path=args.matrix_registry,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **{key: payload[key] for key in ("status", "case_count", "unique_matrix_count", "split_counts", "freeze_blockers")}}, sort_keys=True))
    return 0 if not payload["split_leakage"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

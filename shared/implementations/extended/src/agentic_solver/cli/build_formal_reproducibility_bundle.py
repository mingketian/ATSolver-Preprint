"""Hash formal artifacts and fail closed on public-data leakage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.reproducibility import build_reproducibility_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = build_reproducibility_bundle(
        repo_root=args.repo_root.resolve(),
        result_root=args.result_root.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps({key: payload[key] for key in ("status", "artifact_count", "replay_certificate_count")}, sort_keys=True))
    return 0 if payload["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

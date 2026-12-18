"""Build the complete paper-facing evidence bundle from completed campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.evidence_bundle import build_formal_evidence_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--campaign-plan", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--allow-development-artifacts", action="store_true")
    args = parser.parse_args(argv)
    result = build_formal_evidence_bundle(
        campaign_root=args.campaign_root,
        aggregate_dir=args.aggregate_dir,
        output_dir=args.output_dir,
        allow_development_artifacts=args.allow_development_artifacts,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        campaign_plan=args.campaign_plan,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

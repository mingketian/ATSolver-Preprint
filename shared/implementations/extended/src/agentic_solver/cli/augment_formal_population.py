"""Add plan-used development/corpus provenance to a canonical population."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.population import augment_population_for_plans


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-population", type=Path, required=True)
    parser.add_argument("--source-population", type=Path, required=True)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    base = json.loads(args.base_population.read_text(encoding="utf-8"))
    source = json.loads(args.source_population.read_text(encoding="utf-8"))
    plans = [load_campaign_plan(path, require_frozen=False) for path in args.plan]
    payload = augment_population_for_plans(
        base_population=base,
        source_population=source,
        plans=plans,
        repo_root=args.repo_root.resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "candidate_sha256": payload["candidate_sha256"],
                "case_count": payload["case_count"],
                "split_counts": payload["split_counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

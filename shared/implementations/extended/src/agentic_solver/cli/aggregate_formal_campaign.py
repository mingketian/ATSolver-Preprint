"""Aggregate a formal campaign tree into statistics and publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.aggregate import aggregate_campaign_tree


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument(
        "--campaign-plan",
        type=Path,
        help="Frozen formal campaign plan; mandatory unless --allow-development-artifacts is used.",
    )
    parser.add_argument("--failure-penalty-sec", type=float)
    parser.add_argument("--bootstrap-samples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--legacy-artifact-dir",
        type=Path,
        help="optional preserved old-repository artifacts for the complete metric catalog",
    )
    parser.add_argument("--allow-development-artifacts", action="store_true")
    args = parser.parse_args(argv)
    if not args.allow_development_artifacts and args.campaign_plan is None:
        raise SystemExit("formal aggregation requires --campaign-plan")
    if args.campaign_plan is not None:
        from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan

        plan = load_campaign_plan(
            args.campaign_plan,
            require_frozen=not args.allow_development_artifacts,
        )
        expected = {
            "failure_penalty_sec": plan.failure_penalty_sec,
            "bootstrap_samples": plan.bootstrap_samples,
            "seed": plan.analysis_seed,
        }
        supplied = {
            "failure_penalty_sec": args.failure_penalty_sec,
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
        }
        for key, value in supplied.items():
            if value is not None and value != expected[key]:
                raise SystemExit(
                    f"--{key.replace('_', '-')}={value} conflicts with frozen campaign value {expected[key]}"
                )
        args.failure_penalty_sec = expected["failure_penalty_sec"]
        args.bootstrap_samples = expected["bootstrap_samples"]
        args.seed = expected["seed"]
    else:
        if args.failure_penalty_sec is None:
            raise SystemExit("development aggregation requires --failure-penalty-sec")
        args.bootstrap_samples = args.bootstrap_samples or 1000
        args.seed = args.seed if args.seed is not None else 0
    result = aggregate_campaign_tree(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        population_manifest=args.population_manifest,
        campaign_plan=args.campaign_plan,
        allow_development_artifacts=args.allow_development_artifacts,
        failure_penalty_sec=args.failure_penalty_sec,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        legacy_artifact_dir=args.legacy_artifact_dir,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

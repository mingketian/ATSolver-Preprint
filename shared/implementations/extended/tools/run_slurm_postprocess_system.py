#!/usr/bin/env python3
"""Merge retiming tiers, aggregate 56 estimands, and postflight one system."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_solver.cli.aggregate_formal_campaign import main as aggregate_main
from agentic_solver.formal_protocol.postflight import audit_final_native_campaign_tree
from agentic_solver.formal_protocol.reporting import atomic_write_json
from merge_slurm_retiming_tiers import main as merge_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--merged-root", type=Path, required=True)
    parser.add_argument("--retiming-root", type=Path, required=True)
    parser.add_argument("--frozen-plan-dir", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--system-position", type=int)
    parser.add_argument("--expected-retiming-tier-count", type=int, default=4)
    parser.add_argument(
        "--system",
        action="append",
        help="ordered system scope; repeat to override the canonical seven",
    )
    args = parser.parse_args(argv)

    canonical_systems = (
        "fixed_default",
        "direct_one_shot",
        "direct_best_of_n",
        "expert_guided_one_shot",
        "expert_guided_best_of_n",
        "atsolver",
        "best_of_n_seeded_atsolver",
    )
    systems = tuple(args.system or canonical_systems)
    if not systems or len(systems) != len(set(systems)):
        raise ValueError("system scope must be nonempty and unique")
    if any(system not in canonical_systems for system in systems):
        raise ValueError("unknown system in postprocessing scope")
    position = args.system_position
    if position is None:
        position = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    if position < 0 or position >= len(systems):
        raise ValueError("invalid system position")
    system = systems[position]
    campaigns = args.merged_root / "systems" / system / "campaigns"
    plan = args.frozen_plan_dir / f"{system}.frozen.json"
    if not plan.is_file():
        nested_plan = (
            args.frozen_plan_dir
            / f"core_{system}"
            / "campaign_plan.frozen.json"
        )
        if nested_plan.is_file():
            plan = nested_plan
    result_root = args.output_root / system
    retiming_summary = result_root / "retiming" / "retiming_summary.json"
    aggregate = result_root / "aggregate"
    postflight = result_root / "POSTFLIGHT_AUDIT.json"
    if result_root.exists():
        raise SystemExit(f"refusing to overwrite postprocessing output: {result_root}")
    result_root.mkdir(parents=True)

    merge_result = merge_main(
        [
            "--campaigns", str(campaigns),
            "--retiming-root", str(args.retiming_root),
            "--system", system,
            "--output", str(retiming_summary),
            "--expected-tier-count", str(args.expected_retiming_tier_count),
        ]
    )
    if merge_result:
        return merge_result
    aggregate_result = aggregate_main(
        [
            "--input-dir", str(campaigns),
            "--output-dir", str(aggregate),
            "--population-manifest", str(args.population),
            "--campaign-plan", str(plan),
        ]
    )
    if aggregate_result:
        return aggregate_result
    audit = audit_final_native_campaign_tree(
        plan_path=plan,
        campaigns_dir=campaigns,
        aggregate_dir=aggregate,
        repo_root=args.repo_root,
    )
    atomic_write_json(postflight, audit)
    print(json.dumps({"system": system, "postflight": audit["status"]}, sort_keys=True))
    return 0 if audit["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

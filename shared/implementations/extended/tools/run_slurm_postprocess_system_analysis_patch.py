#!/usr/bin/env python3
"""Aggregate one system with an isolated analysis patch, then audit against main."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from agentic_solver.cli.aggregate_formal_campaign import main as aggregate_main
from agentic_solver.formal_protocol.reporting import atomic_write_json
import agentic_solver.formal_protocol.aggregate as aggregate_module
from merge_slurm_retiming_tiers import main as merge_main


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--merged-root", type=Path, required=True)
    parser.add_argument("--retiming-root", type=Path, required=True)
    parser.add_argument("--frozen-plan-dir", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--expected-retiming-tier-count", type=int, default=4)
    args = parser.parse_args(argv)

    system = args.system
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
    patch_record = result_root / "ANALYSIS_PATCH.json"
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

    patched_aggregate = Path(aggregate_module.__file__).resolve()
    main_aggregate = (
        args.repo_root / "src" / "agentic_solver" / "formal_protocol" / "aggregate.py"
    ).resolve()
    record = {
        "schema_version": "atsolver-analysis-patch-v1",
        "scope": "advisor_population_aggregation_compatibility_only",
        "reason": (
            "Formal preflight accepts the hash-bound advisor population schema, so "
            "aggregation must derive its provenance maps from that same schema."
        ),
        "patched_aggregate_path": str(patched_aggregate),
        "patched_aggregate_sha256": _sha256(patched_aggregate),
        "github_main_aggregate_path": str(main_aggregate),
        "github_main_aggregate_sha256": _sha256(main_aggregate),
        "experiment_outputs_modified": False,
    }
    atomic_write_json(patch_record, record)

    postflight_cli = (
        args.repo_root
        / "src"
        / "agentic_solver"
        / "cli"
        / "postflight_final_native_campaign.py"
    )
    audit_env = dict(os.environ)
    audit_env["PYTHONPATH"] = str((args.repo_root / "src").resolve())
    completed = subprocess.run(
        [
            sys.executable,
            str(postflight_cli.resolve()),
            "--repo-root", str(args.repo_root.resolve()),
            "--plan", str(plan.resolve()),
            "--campaigns", str(campaigns.resolve()),
            "--aggregate", str(aggregate.resolve()),
            "--output", str(postflight.resolve()),
        ],
        check=False,
        env=audit_env,
    )
    print(
        json.dumps(
            {
                "analysis_patch": str(patch_record),
                "postflight": str(postflight),
                "system": system,
            },
            sort_keys=True,
        )
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())

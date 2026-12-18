"""Build the separate current-runtime Paper320 compatibility panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.paper320_compatibility import (
    build_paper320_population_candidate,
    build_paper320_compatibility_plan,
)
from agentic_solver.benchmark.paper320 import audit_paper320_manifest
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    base_plan = FormalCampaignPlan.model_validate(
        json.loads(args.base_plan.read_text(encoding="utf-8"))
    )
    plan, audit = build_paper320_compatibility_plan(
        base_plan=base_plan,
        manifest_path=args.source_manifest,
    )
    if audit["status"] != "pass":
        raise SystemExit("Paper320 adapter audit failed: " + "; ".join(audit["blockers"]))
    population = build_paper320_population_candidate(plan=plan, repo_root=Path.cwd())
    if population["status"] != "ready_for_review":
        raise SystemExit(
            "Paper320 population has blockers: "
            + "; ".join(population["freeze_blockers"])
        )
    source_audit = audit_paper320_manifest(args.source_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir / "paper320_compatibility_campaign_plan.candidate.json"
    audit_path = args.output_dir / "paper320_compatibility_audit.json"
    population_path = args.output_dir / "paper320_population.candidate.json"
    source_audit_path = args.output_dir / "paper320_source_audit.json"
    plan_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    population_path.write_text(
        json.dumps(population, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    source_audit_path.write_text(
        json.dumps(source_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "plan_path": str(plan_path),
                "plan_sha256": plan.plan_sha256,
                "audit_path": str(audit_path),
                "population_path": str(population_path),
                "population_candidate_sha256": population["candidate_sha256"],
                "source_audit_path": str(source_audit_path),
                "workload_count": len(plan.workloads),
                "status": audit["status"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

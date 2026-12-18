"""Build the one executable campaign plan for the unified S/M/Q dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.unified_benchmark_plan import (
    build_unified_benchmark_campaign_plan,
    build_unified_benchmark_execution_view,
    build_unified_benchmark_population,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--template-plan", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--output-population", type=Path, required=True)
    parser.add_argument("--regime", action="append", choices=("S", "M", "Q"))
    parser.add_argument("--protocol-sha")
    parser.add_argument("--plan-id")
    parser.add_argument(
        "--purpose",
        choices=("development_pilot", "experience_corpus_build", "formal_evaluation"),
        default="formal_evaluation",
    )
    parser.add_argument("--analysis-revision")
    args = parser.parse_args(argv)

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    template = load_campaign_plan(args.template_plan, require_frozen=False)
    if any(
        (
            args.regime,
            args.protocol_sha,
            args.plan_id,
            args.analysis_revision,
            args.purpose != "formal_evaluation",
        )
    ):
        plan = build_unified_benchmark_execution_view(
            dataset=dataset,
            template_plan=template,
            dataset_path=str(args.dataset),
            regimes=tuple(args.regime or ("S", "M", "Q")),
            protocol_sha256=args.protocol_sha or template.protocol_sha256,
            plan_id=args.plan_id or "atsolver-final-unified-smq-candidate",
            purpose=args.purpose,
            analysis_revision=args.analysis_revision or "formal-analysis-v7-unified-smq",
        )
    else:
        plan = build_unified_benchmark_campaign_plan(
            dataset=dataset,
            template_plan=template,
            dataset_path=str(args.dataset),
        )
    population = build_unified_benchmark_population(
        dataset,
        repo_root=args.repo_root.resolve(),
    )
    args.output_plan.parent.mkdir(parents=True, exist_ok=True)
    args.output_population.parent.mkdir(parents=True, exist_ok=True)
    args.output_plan.write_text(
        json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.output_population.write_text(
        json.dumps(population, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "plan_sha256": plan.plan_sha256,
                "workload_count": len(plan.workloads),
                "population_case_count": population["case_count"],
                "population_status": population["status"],
            },
            sort_keys=True,
        )
    )
    return 0 if population["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

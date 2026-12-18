#!/usr/bin/env python3
"""Copy a completed study job's evidence into the repository.

Campaign trees are large and hold provider payloads, so they stay outside the
repository. What lands here is what a reader needs to check a claim: the
aggregate tables, the postflight audit, the completion record, the figures, and
a compact summary of the outcome.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

AGGREGATE_KEEP = (
    "formal_evaluation_summary.json",
    "paired_comparisons.json",
    "paired_comparisons_pooled_diagnostic.json",
    "formal_metric_registry.json",
    "rq2_primary_paired_risk_differences.json",
    "success_at_k.csv",
)
TOP_KEEP = ("POSTFLIGHT_AUDIT.json", "STUDY_JOB_COMPLETE.json", "PREFLIGHT.execution.json")


def _summary(aggregate: Path) -> dict:
    path = aggregate / "formal_evaluation_summary.json"
    if not path.is_file():
        return {}
    s = json.loads(path.read_text(encoding="utf-8"))
    arms = s.get("arm_summary", {})
    return {
        "workload_count": s.get("workload_count"),
        "run_count": s.get("run_count"),
        "applicable_run_count": s.get("applicable_run_count"),
        "terminal_outcome_counts": s.get("terminal_outcome_counts"),
        "infrastructure_failure_count": s.get("infrastructure_failure_count"),
        "paired_comparison_count": s.get("paired_comparison_count"),
        "failure_category_counts": s.get("failure_category_counts"),
        "arms": {
            name: {
                "run_count": a.get("run_count"),
                "success_count": a.get("success_count"),
                "success_rate": a.get("success_rate"),
                "median_full_search_lifecycle_wall_time_sec": a.get(
                    "median_full_search_lifecycle_wall_time_sec"
                ),
                "restricted_mean_trusted_work_to_first_acceptance_sec": a.get(
                    "restricted_mean_trusted_work_to_first_acceptance_sec"
                ),
                "median_selected_deployment_time_sec_among_satisfying": a.get(
                    "median_selected_deployment_time_sec_among_satisfying"
                ),
                "peak_rss_bytes_max": a.get("peak_rss_bytes_max"),
                "total_provider_cost_usd_known_component": a.get(
                    "total_provider_cost_usd_known_component"
                ),
                "total_tokens": a.get("total_tokens"),
                "provider_failure_count": a.get("provider_failure_count"),
            }
            for name, a in sorted(arms.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)

    job = args.job_dir
    if not (job / "STUDY_JOB_COMPLETE.json").is_file():
        raise SystemExit(f"{job.name} has no completion record; nothing to archive")

    out = args.destination / job.name
    (out / "aggregate").mkdir(parents=True, exist_ok=True)
    copied = []
    for name in TOP_KEEP:
        src = job / name
        if src.is_file():
            shutil.copy2(src, out / name)
            copied.append(name)
    aggregate = job / "aggregate"
    for name in AGGREGATE_KEEP:
        src = aggregate / name
        if src.is_file():
            shutil.copy2(src, out / "aggregate" / name)
            copied.append(f"aggregate/{name}")
    for figure in sorted(aggregate.glob("*.png")):
        shutil.copy2(figure, out / "aggregate" / figure.name)
        copied.append(f"aggregate/{figure.name}")

    summary = _summary(aggregate)
    (out / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    postflight = json.loads((job / "POSTFLIGHT_AUDIT.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "job": job.name,
                "destination": str(out),
                "files": len(copied) + 1,
                "postflight": postflight.get("status"),
                "success_rates": {
                    n: a["success_rate"] for n, a in summary.get("arms", {}).items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

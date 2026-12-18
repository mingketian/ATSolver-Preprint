#!/usr/bin/env python3
"""Merge the expected memory-homogeneous retiming summaries for one formal system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path


def _verified_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    observed = str(payload.get("retiming_sha256") or "")
    unsigned = {key: value for key, value in payload.items() if key != "retiming_sha256"}
    if observed != canonical_sha256(unsigned):
        raise ValueError(f"retiming summary self-hash mismatch: {path}")
    if payload.get("summary_rows_sha256") != canonical_sha256(payload.get("summary") or []):
        raise ValueError(f"retiming summary-row hash mismatch: {path}")
    if payload.get("deployment_winners_sha256") != canonical_sha256(payload.get("deployment_winners") or []):
        raise ValueError(f"retiming winner hash mismatch: {path}")
    return payload


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row["campaign_id"]), str(row["workload_id"]), str(row["arm_id"]),
        int(row["source_repetition"]), str(row["proposal_sha256"]),
    )


def _group_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(row["campaign_id"]),
        str(row["arm_id"]),
        int(row["source_repetition"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaigns", type=Path, required=True)
    parser.add_argument("--retiming-root", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-tier-count", type=int, default=4)
    args = parser.parse_args(argv)
    if args.expected_tier_count < 1:
        raise ValueError("expected tier count must be positive")

    component_paths = sorted((args.retiming_root / args.system).glob("memory_*/retiming_summary.json"))
    if len(component_paths) != args.expected_tier_count:
        raise ValueError(
            f"expected {args.expected_tier_count} retiming tiers for "
            f"{args.system}, found {len(component_paths)}"
        )
    components = [_verified_summary(path) for path in component_paths]
    scalar_fields = ("mode", "repeat_count", "protocol_sha256", "implementation_snapshot_sha256")
    for field in scalar_fields:
        values = {json.dumps(item.get(field), sort_keys=True) for item in components}
        if len(values) != 1:
            raise ValueError(f"retiming tiers disagree on {field}")

    bindings = []
    online_success_groups: set[tuple[str, str, int]] = set()
    for path in sorted(args.campaigns.glob("**/private/campaign.json")):
        campaign, _ = load_completed_campaign_path(path)
        bindings.append(
            {
                "campaign_id": campaign.campaign_id,
                "campaign_sha256": canonical_sha256(campaign),
                "protocol_sha256": campaign.protocol_sha256,
            }
        )
        for arm_id, isolated_rows in campaign.arm_results.items():
            for source_repetition, isolated in enumerate(isolated_rows):
                if isolated.result is not None and bool(isolated.result.satisfied):
                    online_success_groups.add(
                        (campaign.campaign_id, str(arm_id), source_repetition)
                    )
    if not bindings:
        raise ValueError("full system campaign tree is empty")
    source_summaries = sorted(
        [row for item in components for row in item.get("summary") or []], key=_row_key
    )
    source_winners = sorted(
        [row for item in components for row in item.get("deployment_winners") or []], key=_row_key
    )
    if len({_row_key(row) for row in source_summaries}) != len(source_summaries):
        raise ValueError("retiming tier summaries overlap")
    if len({_row_key(row) for row in source_winners}) != len(source_winners):
        raise ValueError("retiming tier winners overlap")

    source_candidate_groups = {_group_key(row) for row in source_summaries}
    missing_online_success_groups = online_success_groups - source_candidate_groups
    if missing_online_success_groups:
        raise ValueError(
            "retiming tiers omit online-success groups: "
            f"{sorted(missing_online_success_groups)[:10]}"
        )
    unexpected_winner_groups = {
        _group_key(row) for row in source_winners
    } - source_candidate_groups
    if unexpected_winner_groups:
        raise ValueError(
            "retiming winners are not backed by candidate summaries: "
            f"{sorted(unexpected_winner_groups)[:10]}"
        )

    # Selected-incumbent deployment retiming is claim-bearing only for runs
    # that satisfied the frozen online verifier.  Joint Q runs can retain an
    # accepted intermediate proposal even when the final joint contract fails;
    # those source groups are useful diagnostic work, but must not enter the
    # aggregate's online-success coverage set.
    summaries = [
        row for row in source_summaries if _group_key(row) in online_success_groups
    ]
    winners = [
        row for row in source_winners if _group_key(row) in online_success_groups
    ]
    included_candidate_groups = {_group_key(row) for row in summaries}
    included_winner_groups = {_group_key(row) for row in winners}
    if included_candidate_groups != online_success_groups:
        raise ValueError("filtered retiming coverage does not equal online-success coverage")
    excluded_groups = source_candidate_groups - online_success_groups

    component_binding = [
        {"path": str(path.resolve()), "retiming_sha256": item["retiming_sha256"]}
        for path, item in zip(component_paths, components, strict=True)
    ]
    payload = {
        "mode": components[0]["mode"],
        "repeat_count": components[0]["repeat_count"],
        "raw_run_count": sum(int(row["repeat_count"]) for row in summaries),
        "candidate_count": len(summaries),
        "all_retimed_runs_satisfied": all(
            int(row["satisfied_count"]) == int(row["repeat_count"])
            for row in summaries
        ),
        "protocol_sha256": components[0]["protocol_sha256"],
        "input_campaign_set_sha256": canonical_sha256(sorted(bindings, key=lambda row: row["campaign_id"])),
        "retiming_run_manifest_sha256": canonical_sha256(
            {
                "components": component_binding,
                "coverage_filter": "online_satisfied_selected_incumbent_v1",
                "online_success_groups_sha256": canonical_sha256(
                    sorted(online_success_groups)
                ),
            }
        ),
        "implementation_snapshot_sha256": components[0]["implementation_snapshot_sha256"],
        "raw_rows_sha256": canonical_sha256(
            {
                "component_raw_rows_sha256s": [
                    item["raw_rows_sha256"] for item in components
                ],
                "included_candidate_groups_sha256": canonical_sha256(
                    sorted(included_candidate_groups)
                ),
            }
        ),
        "summary_rows_sha256": canonical_sha256(summaries),
        "summary": summaries,
        "deployment_winners": winners,
        "deployment_winners_sha256": canonical_sha256(winners),
        "all_candidate_groups_have_stable_winner": (
            included_candidate_groups == included_winner_groups
        ),
        "deployment_selection_basis": components[0]["deployment_selection_basis"],
        "slurm_memory_tier_components": component_binding,
        "coverage_filter": "online_satisfied_selected_incumbent_v1",
        "source_candidate_group_count": len(source_candidate_groups),
        "excluded_online_failure_candidate_group_count": len(excluded_groups),
        "excluded_online_failure_candidate_groups_sha256": canonical_sha256(
            sorted(excluded_groups)
        ),
    }
    payload["retiming_sha256"] = canonical_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"system": args.system, "candidate_count": len(summaries), "raw_run_count": payload["raw_run_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

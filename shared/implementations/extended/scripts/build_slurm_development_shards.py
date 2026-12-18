#!/usr/bin/env python3
"""Shard the seven current core systems by exact Slurm memory contract.

The source plans remain unchanged.  Each emitted plan is explicitly labelled
development evidence, retains one source system's prompts/budgets/workloads,
and contains only workloads whose cgroup ``memory.max`` contract is identical.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256


CORE_SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)


def _chunks(values: list, size: int) -> Iterable[list]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-plan-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--system", action="append", choices=CORE_SYSTEMS)
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be positive")
    systems = tuple(args.system or CORE_SYSTEMS)
    if len(set(systems)) != len(systems):
        raise ValueError("--system values must be unique")

    sources = {}
    for system in systems:
        path = args.core_plan_dir / f"{system}.candidate.json"
        plan = load_campaign_plan(path, require_frozen=False)
        if plan.status != "draft" or plan.purpose != "formal_evaluation":
            raise ValueError(f"source core plan is not a draft formal candidate: {path}")
        if plan.evaluation_panel.get("comparison_system_id") != system:
            raise ValueError(f"source system binding mismatch: {path}")
        sources[system] = (path.resolve(), plan)

    protocols = {plan.protocol_sha256 for _, plan in sources.values()}
    if len(protocols) != 1:
        raise ValueError("source core plans have mixed protocol hashes")
    reference_ids: tuple[str, ...] | None = None
    for system, (_path, plan) in sources.items():
        ids = tuple(item.workload.workload_id for item in plan.workloads)
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"source workload order mismatch for {system}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tier_rows: dict[int, list[dict]] = {}
    source_bindings = {}
    for system, (source_path, source) in sources.items():
        source_bindings[system] = {
            "path": str(source_path),
            "plan_id": source.plan_id,
            "plan_sha256": source.plan_sha256,
            "workload_count": len(source.workloads),
        }
        by_memory: dict[int, list] = {}
        for item in source.workloads:
            memory_bytes = int(item.workload.contract.peak_memory_bytes)
            by_memory.setdefault(memory_bytes, []).append(item)
        for memory_bytes, workloads in sorted(by_memory.items()):
            for chunk_index, chunk in enumerate(_chunks(workloads, args.chunk_size)):
                memory_mib = memory_bytes // (1024 * 1024)
                shard_id = f"{system}__m{memory_mib}__c{chunk_index:03d}"
                plan_path = (
                    args.output_dir
                    / "plans"
                    / f"memory_{memory_mib}MiB"
                    / f"{shard_id}.json"
                )
                panel = {
                    **dict(source.evaluation_panel),
                    "evidence_tier": "development",
                    "source_core_plan_id": source.plan_id,
                    "source_core_plan_sha256": source.plan_sha256,
                    "resource_evidence_mode": "slurm_external_cgroup_v2",
                    "result_pooling_rule": (
                        "development shards may be joined only after exact system, "
                        "protocol, workload, contract, repetition, and memory-tier checks"
                    ),
                    "slurm_development_shard": {
                        "shard_id": shard_id,
                        "chunk_index": chunk_index,
                        "chunk_size_limit": args.chunk_size,
                        "memory_limit_bytes": memory_bytes,
                        "workload_count": len(chunk),
                    },
                }
                shard = bind_campaign_plan(
                    source.model_copy(
                        update={
                            "plan_id": f"{source.plan_id}-slurm-development-{memory_mib}-{chunk_index:03d}",
                            "status": "draft",
                            "purpose": "development_pilot",
                            "workloads": chunk,
                            "evaluation_panel": panel,
                            "artifact_bindings": None,
                            "plan_sha256": None,
                            "analysis_revision": "slurm_external_development_shard_v1",
                        }
                    )
                )
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                plan_path.write_text(
                    json.dumps(shard.model_dump(mode="json"), indent=2, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )
                expected_campaigns = sum(
                    len(item.research_questions) * len(shard.seeds)
                    for item in shard.workloads
                )
                tier_rows.setdefault(memory_bytes, []).append(
                    {
                        "shard_id": shard_id,
                        "system_id": system,
                        "memory_limit_bytes": memory_bytes,
                        "memory_limit_mib": memory_mib,
                        "chunk_index": chunk_index,
                        "workload_count": len(chunk),
                        "expected_campaign_count": expected_campaigns,
                        "plan_path": str(plan_path.resolve()),
                        "plan_sha256": shard.plan_sha256,
                        "provider": shard.provider.provider,
                    }
                )

    tiers = []
    all_rows = []
    for memory_bytes, rows in sorted(tier_rows.items()):
        rows.sort(key=lambda row: (row["system_id"], row["chunk_index"]))
        for array_index, row in enumerate(rows):
            row["array_index"] = array_index
        memory_mib = memory_bytes // (1024 * 1024)
        manifest_path = args.output_dir / f"manifest_memory_{memory_mib}MiB.json"
        manifest_payload = {
            "schema_version": "atsolver-slurm-development-tier-v1",
            "protocol_sha256": next(iter(protocols)),
            "memory_limit_bytes": memory_bytes,
            "memory_limit_mib": memory_mib,
            "rows": rows,
        }
        manifest_payload["manifest_sha256"] = canonical_sha256(manifest_payload)
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tiers.append(
            {
                "memory_limit_bytes": memory_bytes,
                "memory_limit_mib": memory_mib,
                "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": manifest_payload["manifest_sha256"],
                "array_task_count": len(rows),
                "expected_campaign_count": sum(
                    int(row["expected_campaign_count"]) for row in rows
                ),
            }
        )
        all_rows.extend(rows)

    master = {
        "schema_version": "atsolver-slurm-development-shards-v1",
        "evidence_tier": "development",
        "protocol_sha256": next(iter(protocols)),
        "chunk_size": args.chunk_size,
        "systems": list(systems),
        "source_plans": source_bindings,
        "workload_count_per_system": len(reference_ids or ()),
        "shard_count": len(all_rows),
        "expected_campaign_count": sum(
            int(row["expected_campaign_count"]) for row in all_rows
        ),
        "tiers": tiers,
    }
    master["manifest_sha256"] = canonical_sha256(master)
    master_path = args.output_dir / "SHARD_MANIFEST.json"
    master_path.write_text(
        json.dumps(master, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(master_path), **master}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

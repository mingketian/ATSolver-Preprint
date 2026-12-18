#!/usr/bin/env python3
"""Build outcome-blind Slurm execution projections of frozen core plans.

This governance tool does not alter the registered systems, prompts, budgets,
workloads, or implementation snapshot.  It partitions each complete frozen
plan by its exact memory contract and records an exact-union audit before any
claim-bearing result exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

from agentic_solver.formal_protocol.campaign_plan import (
    audit_frozen_campaign_plan,
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json


CORE_SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)

CORE_ARTIFACT_FILES = (
    "population_manifest.json",
    "contract_grid.json",
    "action_registry.json",
    "verifier_protocol.json",
    "arm_assignments.json",
    "lifecycle_protocol.json",
    "analysis_plan.json",
)


def _chunks(values: list[Any], size: int) -> Iterable[list[Any]]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _workload_sha256(item: Any) -> str:
    return canonical_sha256(item.model_dump(mode="json"))


def _campaign_ids(plan: Any) -> list[str]:
    return [
        f"{plan.plan_id}:{item.workload.workload_id}:{rq}:seed{seed}"
        for item in plan.workloads
        for seed in plan.seeds
        for rq in item.research_questions
    ]


def _verify_self_hash(payload: dict[str, Any]) -> None:
    expected = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if expected != canonical_sha256(unsigned):
        raise ValueError("manifest self-hash mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resource-wrapper", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=10)
    args = parser.parse_args(argv)
    frozen_dir = args.frozen_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace existing output: {output_dir}")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be positive")
    for path in (args.resource_wrapper, args.runner):
        if not path.resolve().is_file():
            raise SystemExit(f"governance tool is unavailable: {path}")

    sources: dict[str, tuple[Path, Any]] = {}
    protocols: set[str] = set()
    reference_ids: tuple[str, ...] | None = None
    reference_workload_hashes: dict[str, str] | None = None
    for system in CORE_SYSTEMS:
        path = frozen_dir / f"{system}.frozen.json"
        plan = load_campaign_plan(path, require_frozen=True)
        panel = plan.evaluation_panel
        if plan.purpose != "formal_evaluation":
            raise ValueError(f"source is not a formal evaluation: {path}")
        if panel.get("comparison_system_id") != system:
            raise ValueError(f"source system binding mismatch: {path}")
        ids = tuple(item.workload.workload_id for item in plan.workloads)
        hashes = {
            item.workload.workload_id: _workload_sha256(item)
            for item in plan.workloads
        }
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate source workload ids: {path}")
        if reference_ids is None:
            reference_ids = ids
            reference_workload_hashes = hashes
        elif ids != reference_ids:
            raise ValueError(f"source workload order mismatch: {system}")
        elif hashes != reference_workload_hashes:
            raise ValueError(f"source workload content mismatch: {system}")
        protocols.add(str(plan.protocol_sha256))
        sources[system] = (path.resolve(), plan)
    if len(protocols) != 1:
        raise ValueError("source plans have mixed protocol hashes")

    output_dir.mkdir(parents=True)
    tier_rows: dict[int, list[dict[str, Any]]] = {}
    source_bindings: dict[str, dict[str, Any]] = {}
    assigned_by_system: dict[str, list[str]] = {system: [] for system in CORE_SYSTEMS}
    tool_bindings = {
        "builder_path": str(Path(__file__).resolve()),
        "builder_sha256": _sha256_file(Path(__file__).resolve()),
        "resource_wrapper_path": str(args.resource_wrapper.resolve()),
        "resource_wrapper_sha256": _sha256_file(args.resource_wrapper.resolve()),
        "runner_path": str(args.runner.resolve()),
        "runner_sha256": _sha256_file(args.runner.resolve()),
    }

    copied_artifact_dirs: set[Path] = set()
    for system, (source_path, source) in sources.items():
        source_bindings[system] = {
            "path": str(source_path),
            "plan_id": source.plan_id,
            "plan_sha256": source.plan_sha256,
            "workload_count": len(source.workloads),
        }
        by_memory: dict[int, list[Any]] = {}
        for item in source.workloads:
            memory = int(item.workload.contract.peak_memory_bytes or 0)
            if memory <= 0 or memory % (1024 * 1024):
                raise ValueError(f"non-MiB memory contract: {item.workload.workload_id}")
            by_memory.setdefault(memory, []).append(item)
        for memory, workloads in sorted(by_memory.items()):
            memory_mib = memory // (1024 * 1024)
            for chunk_index, chunk in enumerate(_chunks(workloads, args.chunk_size)):
                shard_id = f"{system}__m{memory_mib}__c{chunk_index:03d}"
                plan_dir = output_dir / "plans" / f"memory_{memory_mib}MiB"
                plan_path = plan_dir / f"{shard_id}.frozen.json"
                if plan_dir not in copied_artifact_dirs:
                    plan_dir.mkdir(parents=True, exist_ok=True)
                    for name in CORE_ARTIFACT_FILES:
                        source_artifact = frozen_dir / name
                        if not source_artifact.is_file():
                            raise ValueError(f"missing frozen artifact: {source_artifact}")
                        shutil.copy2(source_artifact, plan_dir / name)
                    copied_artifact_dirs.add(plan_dir)
                workload_ids = [item.workload.workload_id for item in chunk]
                projection_panel = {
                    **dict(source.evaluation_panel),
                    "slurm_formal_execution_projection": {
                        "schema_version": "atsolver-slurm-formal-projection-v1",
                        "shard_id": shard_id,
                        "source_plan_id": source.plan_id,
                        "source_plan_sha256": source.plan_sha256,
                        "memory_limit_bytes": memory,
                        "workload_ids": workload_ids,
                        "outcome_blind": True,
                        "created_before_claim_results": True,
                    },
                    "result_pooling_rule": (
                        "join only after source-plan, protocol, exact workload-object, "
                        "campaign-id, memory-tier, no-overlap, and exact-union checks"
                    ),
                }
                projection = bind_campaign_plan(
                    source.model_copy(
                        update={
                            "workloads": chunk,
                            "evaluation_panel": projection_panel,
                            "plan_sha256": None,
                        }
                    )
                )
                atomic_write_json(plan_path, projection.model_dump(mode="json"))
                blockers = audit_frozen_campaign_plan(projection, plan_path=plan_path)
                if blockers:
                    raise ValueError(
                        f"invalid frozen execution projection {shard_id}: "
                        + ";".join(blockers)
                    )
                observed_hashes = {
                    item.workload.workload_id: _workload_sha256(item)
                    for item in projection.workloads
                }
                expected_hashes = {
                    item.workload.workload_id: _workload_sha256(item)
                    for item in chunk
                }
                if observed_hashes != expected_hashes:
                    raise ValueError(f"projection workload drift: {shard_id}")
                assigned_by_system[system].extend(workload_ids)
                tier_rows.setdefault(memory, []).append(
                    {
                        "shard_id": shard_id,
                        "system_id": system,
                        "memory_limit_bytes": memory,
                        "memory_limit_mib": memory_mib,
                        "workload_ids": workload_ids,
                        "workload_sha256s": observed_hashes,
                        "expected_campaign_ids": _campaign_ids(projection),
                        "expected_campaign_count": len(_campaign_ids(projection)),
                        "projection_plan_path": str(plan_path.resolve()),
                        "projection_plan_sha256": projection.plan_sha256,
                        "source_plan_path": str(source_path),
                        "source_plan_sha256": source.plan_sha256,
                        "protocol_sha256": source.protocol_sha256,
                        "provider": source.provider.provider,
                    }
                )

    exact_union: dict[str, dict[str, Any]] = {}
    for system, (_path, source) in sources.items():
        expected = [item.workload.workload_id for item in source.workloads]
        observed = assigned_by_system[system]
        exact = len(observed) == len(set(observed)) and sorted(observed) == sorted(expected)
        exact_union[system] = {
            "expected_workloads": len(expected),
            "assigned_workloads": len(observed),
            "unique_assigned_workloads": len(set(observed)),
            "exact_union": exact,
        }
        if not exact:
            raise ValueError(f"assignment is not an exact union for {system}")

    tiers: list[dict[str, Any]] = []
    total_shards = 0
    total_campaigns = 0
    for memory, rows in sorted(tier_rows.items()):
        rows.sort(key=lambda row: (CORE_SYSTEMS.index(row["system_id"]), row["shard_id"]))
        for array_index, row in enumerate(rows):
            row["array_index"] = array_index
        memory_mib = memory // (1024 * 1024)
        manifest_path = output_dir / f"manifest_memory_{memory_mib}MiB.json"
        payload = {
            "schema_version": "atsolver-slurm-formal-tier-v1",
            "status": "frozen_before_execution",
            "evidence_tier": "formal_evaluation",
            "protocol_sha256": next(iter(protocols)),
            "memory_limit_bytes": memory,
            "memory_limit_mib": memory_mib,
            "tool_bindings": tool_bindings,
            "rows": rows,
        }
        payload["manifest_sha256"] = canonical_sha256(payload)
        _verify_self_hash(payload)
        atomic_write_json(manifest_path, payload)
        count = sum(int(row["expected_campaign_count"]) for row in rows)
        tiers.append(
            {
                "memory_limit_bytes": memory,
                "memory_limit_mib": memory_mib,
                "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": payload["manifest_sha256"],
                "array_task_count": len(rows),
                "expected_campaign_count": count,
            }
        )
        total_shards += len(rows)
        total_campaigns += count

    master = {
        "schema_version": "atsolver-slurm-formal-shards-v1",
        "status": "frozen_before_execution",
        "evidence_tier": "formal_evaluation",
        "outcome_blind": True,
        "protocol_sha256": next(iter(protocols)),
        "chunk_size": args.chunk_size,
        "systems": list(CORE_SYSTEMS),
        "source_plans": source_bindings,
        "workload_count_per_system": len(reference_ids or ()),
        "shard_count": total_shards,
        "expected_campaign_count": total_campaigns,
        "exact_union_audit": exact_union,
        "tool_bindings": tool_bindings,
        "tiers": tiers,
    }
    master["manifest_sha256"] = canonical_sha256(master)
    _verify_self_hash(master)
    master_path = output_dir / "SHARD_MANIFEST.json"
    atomic_write_json(master_path, master)
    print(
        json.dumps(
            {
                "output": str(master_path),
                "manifest_sha256": master["manifest_sha256"],
                "shard_count": total_shards,
                "expected_campaign_count": total_campaigns,
                "tiers": tiers,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

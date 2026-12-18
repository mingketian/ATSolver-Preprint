#!/usr/bin/env python3
"""Run one hash-bound development shard selected by a Slurm array index."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_solver.cli import run_formal_campaign as campaign_cli
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    array_index = args.array_index
    if array_index is None:
        raw_index = os.environ.get("SLURM_ARRAY_TASK_ID")
        if raw_index is None:
            raise SystemExit("--array-index or SLURM_ARRAY_TASK_ID is required")
        array_index = int(raw_index)

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-slurm-development-tier-v1":
        raise SystemExit("unsupported shard manifest schema")
    observed_manifest_sha = str(payload.get("manifest_sha256") or "")
    unsigned_payload = dict(payload)
    unsigned_payload.pop("manifest_sha256", None)
    if observed_manifest_sha != canonical_sha256(unsigned_payload):
        raise SystemExit("shard manifest hash mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not 0 <= array_index < len(rows):
        raise SystemExit("Slurm array index is outside the shard manifest")
    row = dict(rows[array_index])
    if int(row.get("array_index", -1)) != array_index:
        raise SystemExit("shard manifest array-index binding mismatch")

    plan_path = Path(str(row["plan_path"])).resolve()
    plan = load_campaign_plan(plan_path, require_frozen=False)
    if plan.plan_sha256 != row.get("plan_sha256"):
        raise SystemExit("shard plan hash mismatch")
    if plan.status != "draft" or plan.purpose != "development_pilot":
        raise SystemExit("shard plan is not labelled development evidence")
    system_id = str(row["system_id"])
    if plan.evaluation_panel.get("comparison_system_id") != system_id:
        raise SystemExit("shard system binding mismatch")
    memory_bytes = int(row["memory_limit_bytes"])
    if any(
        int(item.workload.contract.peak_memory_bytes) != memory_bytes
        for item in plan.workloads
    ):
        raise SystemExit("shard mixes workload memory contracts")
    if plan.protocol_sha256 != payload.get("protocol_sha256"):
        raise SystemExit("shard protocol binding mismatch")
    if os.environ.get("ATSOLVER_NATIVE_RESOURCE_MODE") != "formal":
        raise SystemExit("Slurm development shards require formal resource mode")
    if os.environ.get("ATSOLVER_NATIVE_CGROUP_SCOPE_MODE") != "slurm_external":
        raise SystemExit("Slurm development shards require slurm_external scope mode")

    shard_id = str(row["shard_id"])
    output_dir = (args.output_root / system_id / shard_id).resolve()
    registration = output_dir.parent / f"{shard_id}.SHARD_EXECUTION.json"
    registration.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        registration,
        {
            "status": "registered_before_execution",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "manifest_path": str(args.manifest.resolve()),
            "manifest_sha256": observed_manifest_sha,
            "shard_id": shard_id,
            "system_id": system_id,
            "plan_path": str(plan_path),
            "plan_sha256": plan.plan_sha256,
            "protocol_sha256": plan.protocol_sha256,
            "memory_limit_bytes": memory_bytes,
            "expected_campaign_count": int(row["expected_campaign_count"]),
            "evidence_tier": "development",
            "resource_evidence_mode": "slurm_external_cgroup_v2",
        },
    )
    forwarded = [
        "--plan",
        str(plan_path),
        "--output-dir",
        str(output_dir),
        "--allow-development-draft",
        "--resume",
    ]
    if plan.provider.provider == "minimax":
        forwarded.append("--allow-live-api")
    result = campaign_cli.main(forwarded)
    index_path = output_dir / "formal_campaign_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if int(index.get("campaign_count", -1)) != int(row["expected_campaign_count"]):
        raise SystemExit("completed shard campaign count mismatch")
    atomic_write_json(
        registration,
        {
            **json.loads(registration.read_text(encoding="utf-8")),
            "status": "complete",
            "campaign_count": int(index["campaign_count"]),
            "integrity_violations": list(index.get("integrity_violations") or []),
        },
    )
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run one hash-bound formal execution projection selected by Slurm."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-slurm-formal-tier-v1":
        raise SystemExit("unsupported formal tier manifest")
    expected = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if expected != canonical_sha256(unsigned):
        raise SystemExit("formal tier manifest hash mismatch")
    if payload.get("status") != "frozen_before_execution":
        raise SystemExit("formal tier manifest is not frozen before execution")
    return payload


def _campaign_ids(plan: Any) -> list[str]:
    return [
        f"{plan.plan_id}:{item.workload.workload_id}:{rq}:seed{seed}"
        for item in plan.workloads
        for seed in plan.seeds
        for rq in item.research_questions
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    array_index = args.array_index
    if array_index is None:
        raw = os.environ.get("SLURM_ARRAY_TASK_ID")
        if raw is None:
            raise SystemExit("--array-index or SLURM_ARRAY_TASK_ID is required")
        array_index = int(raw)

    manifest_path = args.manifest.resolve()
    payload = _verified_manifest(manifest_path)
    rows = payload.get("rows")
    if not isinstance(rows, list) or not 0 <= array_index < len(rows):
        raise SystemExit("Slurm array index is outside the formal manifest")
    row = dict(rows[array_index])
    if int(row.get("array_index", -1)) != array_index:
        raise SystemExit("formal manifest array-index binding mismatch")

    runner = Path(__file__).resolve()
    bindings = dict(payload.get("tool_bindings") or {})
    if bindings.get("runner_sha256") != _sha256_file(runner):
        raise SystemExit("formal runner hash mismatch")
    if os.environ.get("ATSOLVER_NATIVE_RESOURCE_MODE") != "formal":
        raise SystemExit("formal shard requires formal native resource mode")
    if os.environ.get("ATSOLVER_NATIVE_CGROUP_SCOPE_MODE") != "slurm_external":
        raise SystemExit("formal shard requires slurm_external cgroup mode")

    projection_path = Path(str(row["projection_plan_path"])).resolve()
    source_path = Path(str(row["source_plan_path"])).resolve()
    projection = load_campaign_plan(projection_path, require_frozen=True)
    source = load_campaign_plan(source_path, require_frozen=True)
    if projection.plan_sha256 != row.get("projection_plan_sha256"):
        raise SystemExit("formal projection plan hash mismatch")
    if source.plan_sha256 != row.get("source_plan_sha256"):
        raise SystemExit("source frozen plan hash mismatch")
    if projection.plan_id != source.plan_id:
        raise SystemExit("projection changed the registered plan id")
    if projection.protocol_sha256 != source.protocol_sha256:
        raise SystemExit("projection changed the registered protocol hash")
    if source.protocol_sha256 != payload.get("protocol_sha256"):
        raise SystemExit("formal tier protocol binding mismatch")
    system = str(row["system_id"])
    if projection.evaluation_panel.get("comparison_system_id") != system:
        raise SystemExit("formal projection system binding mismatch")
    workload_ids = [item.workload.workload_id for item in projection.workloads]
    if workload_ids != list(row.get("workload_ids") or []):
        raise SystemExit("formal projection workload assignment mismatch")
    source_by_id = {item.workload.workload_id: item for item in source.workloads}
    for item in projection.workloads:
        source_item = source_by_id.get(item.workload.workload_id)
        if source_item is None or canonical_sha256(item.model_dump(mode="json")) != canonical_sha256(
            source_item.model_dump(mode="json")
        ):
            raise SystemExit("formal projection changed a source workload")
    memory = int(row["memory_limit_bytes"])
    if memory != int(payload["memory_limit_bytes"]) or any(
        int(item.workload.contract.peak_memory_bytes or 0) != memory
        for item in projection.workloads
    ):
        raise SystemExit("formal projection mixes memory contracts")
    expected_ids = _campaign_ids(projection)
    if expected_ids != list(row.get("expected_campaign_ids") or []):
        raise SystemExit("formal projection campaign assignment mismatch")

    shard_id = str(row["shard_id"])
    output_dir = (args.output_root.resolve() / system / shard_id).resolve()
    registration_path = output_dir.parent / f"{shard_id}.FORMAL_SHARD_EXECUTION.json"
    registration_path.parent.mkdir(parents=True, exist_ok=True)
    registration = {
        "schema_version": "atsolver-slurm-formal-execution-v1",
        "status": "registered_before_execution",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": payload["manifest_sha256"],
        "runner_sha256": _sha256_file(runner),
        "shard_id": shard_id,
        "system_id": system,
        "projection_plan_path": str(projection_path),
        "projection_plan_sha256": projection.plan_sha256,
        "source_plan_path": str(source_path),
        "source_plan_sha256": source.plan_sha256,
        "protocol_sha256": source.protocol_sha256,
        "memory_limit_bytes": memory,
        "workload_ids": workload_ids,
        "expected_campaign_ids": expected_ids,
        "expected_campaign_count": len(expected_ids),
        "evidence_tier": "formal_evaluation",
        "resource_evidence_mode": "slurm_external_cgroup_v2",
        "api_key_recorded": False,
    }
    atomic_write_json(registration_path, registration)

    forwarded = [
        "--plan",
        str(projection_path),
        "--output-dir",
        str(output_dir),
        "--resume",
    ]
    if projection.provider.provider in {"minimax", "gemini", "anthropic", "openai"}:
        forwarded.append("--allow-live-api")
    project = Path(os.environ.get("ATSOLVER_QTM_PROJECT", "")).resolve()
    core_runner = project / "scripts/run_final_core_system.py"
    if not project.is_dir() or not core_runner.is_file():
        raise SystemExit("ATSOLVER_QTM_PROJECT does not contain the core runner")
    completed = subprocess.run(
        [sys.executable, str(core_runner), *forwarded],
        cwd=project,
        check=False,
    )
    result = int(completed.returncode)
    if result != 0:
        return result
    index_path = output_dir / "formal_campaign_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    observed_safe_ids = set((index.get("artifacts") or {}).keys())
    expected_safe_ids = {value.replace(":", "__") for value in expected_ids}
    if observed_safe_ids != expected_safe_ids:
        raise SystemExit("completed formal shard campaign-id set mismatch")
    if index.get("integrity_violations"):
        raise SystemExit("completed formal shard contains integrity violations")
    atomic_write_json(
        registration_path,
        {
            **registration,
            "status": "complete",
            "campaign_count": int(index.get("campaign_count", -1)),
            "runtime_implementation_snapshot_sha256": index.get(
                "runtime_implementation_snapshot_sha256"
            ),
            "integrity_violations": [],
        },
    )
    return result


if __name__ == "__main__":
    raise SystemExit(main())

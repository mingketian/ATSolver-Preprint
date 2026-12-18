#!/usr/bin/env python3
"""Run one system/memory retiming cell selected from a frozen tree index."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_solver.cli.retime_formal_campaign import main as retime_main
from agentic_solver.formal_protocol.manifest import canonical_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-index", type=Path, required=True)
    parser.add_argument("--memory-bytes", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--implementation-snapshot", type=Path, required=True)
    parser.add_argument("--system-position", type=int)
    args = parser.parse_args(argv)

    payload = json.loads(args.tree_index.read_text(encoding="utf-8"))
    observed = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if payload.get("schema_version") != "atsolver-slurm-retiming-trees-v1" or observed != canonical_sha256(unsigned):
        raise ValueError("retiming tree index is invalid")
    systems = list(payload["systems"])
    position = args.system_position
    if position is None:
        position = int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
    if position < 0 or position >= len(systems):
        raise ValueError(f"system position is outside [0, {len(systems) - 1}]")
    system = str(systems[position])
    candidates = [
        row for row in payload["records"]
        if str(row["system_id"]) == system and int(row["memory_limit_bytes"]) == args.memory_bytes
    ]
    if len(candidates) != 1:
        raise ValueError(f"tree index does not contain one {system}/{args.memory_bytes} record")
    row = candidates[0]
    output_dir = args.output_root.resolve() / system / f"memory_{args.memory_bytes}"
    result = retime_main(
        [
            "--input-dir", str(row["campaign_tree"]),
            "--output-dir", str(output_dir),
            "--mode", "selected_incumbent",
            "--repeats", "7",
            "--bootstrap-samples", "10000",
            "--seed", "20260810",
            "--implementation-snapshot", str(args.implementation_snapshot.resolve()),
        ]
    )
    registration = {
        "schema_version": "atsolver-slurm-retiming-cell-v1",
        "status": "complete" if result == 0 else "failed",
        "system_id": system,
        "memory_limit_bytes": args.memory_bytes,
        "campaign_count": int(row["campaign_count"]),
        "tree_index_sha256": observed,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    registration["registration_sha256"] = canonical_sha256(registration)
    path = output_dir.parent / f"memory_{args.memory_bytes}.SLURM_RETIMING.json"
    path.write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    raise SystemExit(main())

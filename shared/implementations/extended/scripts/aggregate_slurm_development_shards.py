#!/usr/bin/env python3
"""Audit, aggregate, and compare a complete seven-system Slurm shard run."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from agentic_solver.formal_protocol.aggregate import aggregate_campaign_tree
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json

from build_slurm_development_shards import CORE_SYSTEMS


def _verified_manifest(path: Path, schema: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != schema:
        raise ValueError(f"unsupported manifest schema: {path}")
    expected = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if expected != canonical_sha256(unsigned):
        raise ValueError(f"manifest hash mismatch: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-penalty-sec", type=float, default=180.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args(argv)
    if args.failure_penalty_sec <= 0 or args.bootstrap_samples < 100:
        raise ValueError("invalid comparison analysis settings")

    master = _verified_manifest(
        args.shard_manifest,
        "atsolver-slurm-development-shards-v1",
    )
    if tuple(master.get("systems") or ()) != CORE_SYSTEMS:
        raise ValueError("master manifest is not the canonical seven-system order")
    protocol_sha = str(master["protocol_sha256"])
    rows = []
    for tier in master.get("tiers") or []:
        tier_path = Path(str(tier["manifest_path"]))
        payload = _verified_manifest(
            tier_path,
            "atsolver-slurm-development-tier-v1",
        )
        if payload["manifest_sha256"] != tier["manifest_sha256"]:
            raise ValueError(f"tier manifest is not bound by master: {tier_path}")
        if payload["protocol_sha256"] != protocol_sha:
            raise ValueError(f"tier protocol mismatch: {tier_path}")
        rows.extend(dict(row) for row in payload["rows"])
    if len(rows) != int(master["shard_count"]):
        raise ValueError("master shard count mismatch")

    audit_rows = []
    campaign_ids_by_system: dict[str, set[str]] = {
        system: set() for system in CORE_SYSTEMS
    }
    for row in rows:
        system = str(row["system_id"])
        shard_id = str(row["shard_id"])
        registration_path = (
            args.result_root / system / f"{shard_id}.SHARD_EXECUTION.json"
        )
        if not registration_path.is_file():
            raise ValueError(f"missing shard registration: {registration_path}")
        registration = json.loads(registration_path.read_text(encoding="utf-8"))
        if registration.get("status") != "complete":
            raise ValueError(f"incomplete shard registration: {registration_path}")
        if registration.get("plan_sha256") != row["plan_sha256"]:
            raise ValueError(f"registration plan mismatch: {registration_path}")
        if registration.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"registration protocol mismatch: {registration_path}")
        if registration.get("integrity_violations"):
            raise ValueError(f"shard integrity violation: {registration_path}")
        shard_root = args.result_root / system / shard_id
        index_path = shard_root / "formal_campaign_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        expected_count = int(row["expected_campaign_count"])
        if int(index.get("campaign_count", -1)) != expected_count:
            raise ValueError(f"shard campaign count mismatch: {index_path}")
        if index.get("integrity_violations"):
            raise ValueError(f"campaign index integrity violation: {index_path}")
        if index.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"campaign index protocol mismatch: {index_path}")
        ids = set((index.get("artifacts") or {}).keys())
        overlap = campaign_ids_by_system[system].intersection(ids)
        if overlap:
            raise ValueError(f"duplicate campaign ids for {system}: {sorted(overlap)[:5]}")
        campaign_ids_by_system[system].update(ids)
        audit_rows.append(
            {
                "system_id": system,
                "shard_id": shard_id,
                "memory_limit_bytes": int(row["memory_limit_bytes"]),
                "workload_count": int(row["workload_count"]),
                "campaign_count": len(ids),
                "plan_sha256": row["plan_sha256"],
                "registration": str(registration_path.resolve()),
                "status": "complete",
            }
        )

    expected_per_system = int(master["workload_count_per_system"])
    for system, campaign_ids in campaign_ids_by_system.items():
        if len(campaign_ids) != expected_per_system:
            raise ValueError(
                f"system campaign completeness mismatch: {system} "
                f"observed={len(campaign_ids)} expected={expected_per_system}"
            )

    aggregate_root = args.output_dir / "systems"
    system_args = []
    for system in CORE_SYSTEMS:
        system_output = aggregate_root / system
        aggregate_campaign_tree(
            input_dir=args.result_root / system,
            output_dir=system_output,
            population_manifest=args.population_manifest,
            campaign_plan=None,
            allow_development_artifacts=True,
            failure_penalty_sec=args.failure_penalty_sec,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        with (system_output / "private_run_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            metric_rows = list(csv.DictReader(handle))
        if len(metric_rows) != expected_per_system:
            raise ValueError(f"aggregate row count mismatch for {system}")
        system_args.extend(("--system", f"{system}={system_output.resolve()}"))

    comparison_root = args.output_dir / "comparison"
    comparison_script = Path(__file__).with_name("compare_final_core_systems.py")
    subprocess.run(
        [
            sys.executable,
            str(comparison_script),
            *system_args,
            "--output-dir",
            str(comparison_root),
            "--failure-penalty-sec",
            str(args.failure_penalty_sec),
            "--bootstrap-samples",
            str(args.bootstrap_samples),
            "--seed",
            str(args.seed),
        ],
        check=True,
    )
    audit = {
        "schema_version": "atsolver-slurm-development-completeness-v1",
        "status": "complete",
        "evidence_tier": "development",
        "resource_evidence_mode": "slurm_external_cgroup_v2",
        "protocol_sha256": protocol_sha,
        "master_manifest_sha256": master["manifest_sha256"],
        "system_count": len(CORE_SYSTEMS),
        "campaign_count_per_system": expected_per_system,
        "total_campaign_count": sum(len(ids) for ids in campaign_ids_by_system.values()),
        "shards": audit_rows,
        "comparison_dir": str(comparison_root.resolve()),
    }
    audit["audit_sha256"] = canonical_sha256(audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output_dir / "COMPLETENESS_AUDIT.json", audit)
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(args.output_dir),
                "total_campaign_count": audit["total_campaign_count"],
                "audit_sha256": audit["audit_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

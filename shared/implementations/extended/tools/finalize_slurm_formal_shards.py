#!/usr/bin/env python3
"""Materialize and audit exact unions of completed formal Slurm shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import (
    atomic_write_json,
    load_completed_campaign,
)


CORE_SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_manifest(path: Path, schema: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != schema:
        raise ValueError(f"unsupported manifest schema: {path}")
    expected = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if expected != canonical_sha256(unsigned):
        raise ValueError(f"manifest self-hash mismatch: {path}")
    if payload.get("status") != "frozen_before_execution":
        raise ValueError(f"manifest was not frozen before execution: {path}")
    return payload


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _expected_campaign_ids(plan: Any) -> list[str]:
    return [
        f"{plan.plan_id}:{item.workload.workload_id}:{rq}:seed{seed}"
        for item in plan.workloads
        for seed in plan.seeds
        for rq in item.research_questions
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--system",
        action="append",
        choices=CORE_SYSTEMS,
        help="materialize only this system; repeat for an audited subset (default: all seven)",
    )
    args = parser.parse_args(argv)
    selected_systems = tuple(args.system or CORE_SYSTEMS)
    if len(selected_systems) != len(set(selected_systems)):
        raise ValueError("duplicate --system selection")
    canonical_selected = tuple(
        system for system in CORE_SYSTEMS if system in set(selected_systems)
    )
    if selected_systems != canonical_selected:
        raise ValueError("selected systems must follow the canonical system order")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace existing output: {output_dir}")
    master_path = args.shard_manifest.resolve()
    master = _verified_manifest(master_path, "atsolver-slurm-formal-shards-v1")
    manifest_systems = tuple(str(system) for system in master.get("systems") or ())
    if not manifest_systems or len(manifest_systems) != len(set(manifest_systems)):
        raise ValueError("master manifest system scope must be nonempty and unique")
    if any(system not in CORE_SYSTEMS for system in manifest_systems):
        raise ValueError("master manifest contains an unknown system")
    canonical_manifest_systems = tuple(
        system for system in CORE_SYSTEMS if system in set(manifest_systems)
    )
    if manifest_systems != canonical_manifest_systems:
        raise ValueError("master manifest systems are not in canonical order")
    if any(system not in manifest_systems for system in selected_systems):
        raise ValueError("selected system is absent from the master manifest")
    manifest_selected = tuple(
        system for system in manifest_systems if system in set(selected_systems)
    )
    if selected_systems != manifest_selected:
        raise ValueError("selected systems must follow master manifest order")
    tool_bindings = dict(master.get("tool_bindings") or {})
    runner_path = Path(str(tool_bindings.get("runner_path") or ""))
    if not runner_path.is_file() or _sha256_file(runner_path) != tool_bindings.get(
        "runner_sha256"
    ):
        raise ValueError("formal runner binding drifted before finalization")

    rows: list[dict[str, Any]] = []
    for tier in master.get("tiers") or []:
        tier_path = Path(str(tier["manifest_path"]))
        payload = _verified_manifest(tier_path, "atsolver-slurm-formal-tier-v1")
        if payload["manifest_sha256"] != tier["manifest_sha256"]:
            raise ValueError(f"tier is not bound by master: {tier_path}")
        if payload["protocol_sha256"] != master["protocol_sha256"]:
            raise ValueError(f"tier protocol mismatch: {tier_path}")
        rows.extend(dict(row) for row in payload["rows"])
    if len(rows) != int(master["shard_count"]):
        raise ValueError("master shard count mismatch")

    output_dir.mkdir(parents=True)
    system_audits: list[dict[str, Any]] = []
    total_campaigns = 0
    for system in selected_systems:
        source_binding = dict(master["source_plans"][system])
        source_path = Path(str(source_binding["path"]))
        source_plan = load_campaign_plan(source_path, require_frozen=True)
        if source_plan.plan_sha256 != source_binding["plan_sha256"]:
            raise ValueError(f"source plan drifted: {system}")
        expected_ids = _expected_campaign_ids(source_plan)
        expected_safe = {value.replace(":", "__") for value in expected_ids}
        system_rows = [row for row in rows if row["system_id"] == system]
        assigned_ids = [
            campaign_id
            for row in system_rows
            for campaign_id in row["expected_campaign_ids"]
        ]
        if len(assigned_ids) != len(set(assigned_ids)) or set(assigned_ids) != set(
            expected_ids
        ):
            raise ValueError(f"formal shard campaign assignment is not an exact union: {system}")

        system_root = output_dir / "systems" / system
        campaigns_root = system_root / "campaigns"
        campaigns_root.mkdir(parents=True)
        artifacts: dict[str, Any] = {}
        integrity: list[str] = []
        numerical_environment: dict[str, Any] | None = None
        runtime_sha: str | None = None
        resumed = 0
        rerun_partial = 0
        observed_safe: set[str] = set()
        shard_audits: list[dict[str, Any]] = []
        for row in system_rows:
            shard_id = str(row["shard_id"])
            shard_parent = args.result_root.resolve() / system
            shard_root = shard_parent / shard_id
            registration_path = shard_parent / f"{shard_id}.FORMAL_SHARD_EXECUTION.json"
            registration = json.loads(registration_path.read_text(encoding="utf-8"))
            if registration.get("status") != "complete":
                raise ValueError(f"incomplete formal shard: {registration_path}")
            for key in (
                "projection_plan_sha256",
                "source_plan_sha256",
                "protocol_sha256",
                "memory_limit_bytes",
            ):
                expected_value = row[key]
                if registration.get(key) != expected_value:
                    raise ValueError(f"formal shard registration mismatch {key}: {shard_id}")
            if registration.get("integrity_violations") or registration.get(
                "api_key_recorded"
            ) is not False:
                raise ValueError(f"invalid formal shard registration: {shard_id}")
            index_path = shard_root / "formal_campaign_index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            if index.get("plan_sha256") != row["projection_plan_sha256"]:
                raise ValueError(f"formal shard index plan mismatch: {shard_id}")
            if index.get("protocol_sha256") != source_plan.protocol_sha256:
                raise ValueError(f"formal shard index protocol mismatch: {shard_id}")
            if index.get("integrity_violations") or index.get("api_key_recorded") is not False:
                raise ValueError(f"formal shard index integrity failure: {shard_id}")
            shard_artifacts = dict(index.get("artifacts") or {})
            expected_shard_safe = {
                value.replace(":", "__") for value in row["expected_campaign_ids"]
            }
            if set(shard_artifacts) != expected_shard_safe:
                raise ValueError(f"formal shard campaign set mismatch: {shard_id}")
            overlap = observed_safe.intersection(shard_artifacts)
            if overlap:
                raise ValueError(f"duplicate formal campaigns: {sorted(overlap)[:5]}")
            for safe_id, artifact_binding in shard_artifacts.items():
                source_campaign = shard_root / safe_id
                destination = campaigns_root / safe_id
                if not source_campaign.is_dir():
                    raise ValueError(f"missing completed campaign directory: {source_campaign}")
                shutil.copytree(
                    source_campaign,
                    destination,
                    copy_function=_link_or_copy,
                )
                artifacts[safe_id] = artifact_binding
            observed_safe.update(shard_artifacts)
            integrity.extend(index.get("integrity_violations") or [])
            current_environment = dict(index.get("numerical_thread_environment") or {})
            if numerical_environment is None:
                numerical_environment = current_environment
            elif current_environment != numerical_environment:
                raise ValueError(f"numerical environment differs across shards: {system}")
            current_runtime = str(index.get("runtime_implementation_snapshot_sha256") or "")
            if runtime_sha is None:
                runtime_sha = current_runtime
            elif current_runtime != runtime_sha:
                raise ValueError(f"runtime implementation differs across shards: {system}")
            resumed += int(index.get("resumed_campaign_count") or 0)
            rerun_partial += int(index.get("rerun_partial_campaign_count") or 0)
            shard_audits.append(
                {
                    "shard_id": shard_id,
                    "slurm_job_id": registration.get("slurm_job_id"),
                    "memory_limit_bytes": row["memory_limit_bytes"],
                    "campaign_count": len(shard_artifacts),
                    "projection_plan_sha256": row["projection_plan_sha256"],
                    "status": "complete",
                }
            )
        if observed_safe != expected_safe:
            raise ValueError(f"materialized campaign union is incomplete: {system}")
        if runtime_sha != source_plan.protocol_sha256:
            raise ValueError(f"runtime implementation hash mismatch: {system}")
        for campaign_id in expected_ids:
            campaign, _ = load_completed_campaign(
                campaigns_root / campaign_id.replace(":", "__"),
                expected_campaign_id=campaign_id,
                expected_protocol_sha256=str(source_plan.protocol_sha256),
            )
            if campaign.integrity_violations:
                raise ValueError(f"campaign integrity violation: {campaign_id}")

        merged_index = {
            "plan_id": source_plan.plan_id,
            "plan_sha256": source_plan.plan_sha256,
            "protocol_sha256": source_plan.protocol_sha256,
            "provider": source_plan.provider.model_dump(mode="json"),
            "campaign_count": len(artifacts),
            "integrity_violations": integrity,
            "artifacts": dict(sorted(artifacts.items())),
            "live_api_enabled": source_plan.provider.provider in {"minimax", "gemini"},
            "api_key_recorded": False,
            "resumed_campaign_count": resumed,
            "rerun_partial_campaign_count": rerun_partial,
            "numerical_thread_environment": numerical_environment or {},
            "runtime_implementation_snapshot_sha256": runtime_sha,
            "runtime_module_path": "hash-bound source implementation; see shard registrations",
            "slurm_formal_union": {
                "master_manifest_path": str(master_path),
                "master_manifest_sha256": master["manifest_sha256"],
                "source_plan_sha256": source_plan.plan_sha256,
                "shard_count": len(system_rows),
                "exact_union": True,
            },
        }
        atomic_write_json(campaigns_root / "formal_campaign_index.json", merged_index)
        audit = {
            "schema_version": "atsolver-slurm-formal-system-union-v1",
            "status": "passed",
            "system_id": system,
            "source_plan_sha256": source_plan.plan_sha256,
            "protocol_sha256": source_plan.protocol_sha256,
            "expected_campaign_count": len(expected_ids),
            "observed_campaign_count": len(observed_safe),
            "exact_union": True,
            "no_overlap": True,
            "integrity_violations": [],
            "shards": shard_audits,
        }
        audit["audit_sha256"] = canonical_sha256(audit)
        atomic_write_json(system_root / "SYSTEM_SHARD_UNION_AUDIT.json", audit)
        system_audits.append(audit)
        total_campaigns += len(observed_safe)

    completeness = {
        "schema_version": "atsolver-slurm-formal-completeness-v1",
        "status": "passed",
        "master_manifest_sha256": master["manifest_sha256"],
        "protocol_sha256": master["protocol_sha256"],
        "system_count": len(selected_systems),
        "total_campaign_count": total_campaigns,
        "expected_campaign_count": sum(
            int(row["observed_campaign_count"]) for row in system_audits
        ),
        "master_expected_campaign_count": int(master["expected_campaign_count"]),
        "analysis_scope": (
            "canonical_seven" if selected_systems == CORE_SYSTEMS else "audited_system_subset"
        ),
        "selected_systems": list(selected_systems),
        "excluded_systems": [
            system for system in CORE_SYSTEMS if system not in selected_systems
        ],
        "systems": [
            {
                "system_id": row["system_id"],
                "campaign_count": row["observed_campaign_count"],
                "audit_sha256": row["audit_sha256"],
            }
            for row in system_audits
        ],
    }
    if total_campaigns != sum(
        int(row["observed_campaign_count"]) for row in system_audits
    ):
        raise ValueError("selected campaign count mismatch after finalization")
    completeness["audit_sha256"] = canonical_sha256(completeness)
    atomic_write_json(output_dir / "COMPLETENESS_AUDIT.json", completeness)
    print(json.dumps(completeness, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

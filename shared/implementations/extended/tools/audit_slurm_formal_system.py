#!/usr/bin/env python3
"""Gate a formal Slurm system after all array tasks reach a terminal state.

Slurm can label a batch task OUT_OF_MEMORY when an action inside the exact
workload cgroup reaches its registered paper memory limit.  The trusted
controller is deliberately outside that action cgroup and may still finish the
campaign, record the fail-closed OOM outcome, and write a complete shard.  This
gate accepts that case only when the exact shard union and protocol evidence are
complete.  Missing output and all other scheduler failures remain fatal.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _verified_manifest(path: Path, schema: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != schema:
        raise ValueError(f"unsupported manifest schema: {path}")
    expected = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if expected != _canonical_sha256(unsigned):
        raise ValueError(f"manifest self-hash mismatch: {path}")
    if payload.get("status") != "frozen_before_execution":
        raise ValueError(f"manifest was not frozen before execution: {path}")
    return payload


def _slurm_states(job_ids: str) -> list[dict[str, str]]:
    completed = subprocess.run(
        [
            "sacct",
            "-X",
            "-j",
            job_ids.replace(":", ","),
            "--format=JobIDRaw,State,ExitCode",
            "-n",
            "-p",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 3 or not fields[0].strip():
            continue
        rows.append(
            {
                "job_id_raw": fields[0].strip(),
                "state": fields[1].strip().split()[0].split("+")[0],
                "exit_code": fields[2].strip(),
            }
        )
    if not rows:
        raise ValueError(f"sacct returned no rows for {job_ids}")
    return rows


def _provider_failures(campaign_dir: Path) -> int:
    path = campaign_dir / "public" / "arm_summary.csv"
    with path.open(newline="", encoding="utf-8") as source:
        return sum(
            int(row.get("provider_failure_count") or 0)
            for row in csv.DictReader(source)
        )


def _has_oom_evidence(campaign_dir: Path) -> bool:
    path = campaign_dir / "private" / "runtime_events.append.jsonl"
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return (
        '"memory_oom_event"' in text
        and ('"oom_kill":1' in text or '"oom":1' in text)
    )


def audit(
    *,
    master_path: Path,
    result_root: Path,
    system: str,
    upstream_job_ids: str,
) -> dict[str, Any]:
    master = _verified_manifest(master_path, "atsolver-slurm-formal-shards-v1")
    if system not in list(master.get("systems") or []):
        raise ValueError(f"system is absent from the frozen master manifest: {system}")
    rows: list[dict[str, Any]] = []
    for tier in master.get("tiers") or []:
        tier_path = Path(str(tier["manifest_path"]))
        payload = _verified_manifest(tier_path, "atsolver-slurm-formal-tier-v1")
        if payload.get("manifest_sha256") != tier.get("manifest_sha256"):
            raise ValueError(f"tier binding mismatch: {tier_path}")
        rows.extend(
            dict(row)
            for row in payload.get("rows") or []
            if row.get("system_id") == system
        )
    if not rows:
        raise ValueError(f"no frozen shards found for {system}")

    expected_campaigns = {
        campaign_id for row in rows for campaign_id in row["expected_campaign_ids"]
    }
    observed_campaigns: set[str] = set()
    provider_failure_count = 0
    oom_evidence_campaigns: set[str] = set()
    shard_audits: list[dict[str, Any]] = []
    for row in rows:
        shard_id = str(row["shard_id"])
        parent = result_root / system
        shard_dir = parent / shard_id
        registration_path = parent / f"{shard_id}.FORMAL_SHARD_EXECUTION.json"
        registration = json.loads(registration_path.read_text(encoding="utf-8"))
        if registration.get("status") != "complete":
            raise ValueError(f"incomplete shard registration: {registration_path}")
        for key in (
            "projection_plan_sha256",
            "source_plan_sha256",
            "protocol_sha256",
            "memory_limit_bytes",
            "expected_campaign_count",
        ):
            expected = (
                len(row["expected_campaign_ids"])
                if key == "expected_campaign_count"
                else row[key]
            )
            if registration.get(key) != expected:
                raise ValueError(f"registration mismatch {key}: {shard_id}")
        if registration.get("integrity_violations"):
            raise ValueError(f"shard integrity violation: {shard_id}")
        if registration.get("api_key_recorded") is not False:
            raise ValueError(f"API-key recording invariant failed: {shard_id}")

        index = json.loads(
            (shard_dir / "formal_campaign_index.json").read_text(encoding="utf-8")
        )
        if index.get("plan_sha256") != row["projection_plan_sha256"]:
            raise ValueError(f"shard plan hash mismatch: {shard_id}")
        if index.get("protocol_sha256") != row["protocol_sha256"]:
            raise ValueError(f"shard protocol hash mismatch: {shard_id}")
        if index.get("runtime_implementation_snapshot_sha256") != row["protocol_sha256"]:
            raise ValueError(f"runtime snapshot mismatch: {shard_id}")
        if index.get("integrity_violations") or index.get("api_key_recorded") is not False:
            raise ValueError(f"invalid completed shard index: {shard_id}")
        expected_safe = {
            value.replace(":", "__") for value in row["expected_campaign_ids"]
        }
        artifacts = set((index.get("artifacts") or {}).keys())
        if artifacts != expected_safe:
            raise ValueError(f"campaign set mismatch: {shard_id}")
        overlap = observed_campaigns.intersection(row["expected_campaign_ids"])
        if overlap:
            raise ValueError(f"duplicate formal campaigns: {sorted(overlap)[:3]}")
        observed_campaigns.update(row["expected_campaign_ids"])
        for campaign_id in row["expected_campaign_ids"]:
            campaign_dir = shard_dir / campaign_id.replace(":", "__")
            if not (campaign_dir / "private" / "campaign_completion.json").is_file():
                raise ValueError(f"missing completion record: {campaign_id}")
            if not (campaign_dir / "public" / "integrity_audit.json").is_file():
                raise ValueError(f"missing public integrity audit: {campaign_id}")
            provider_failure_count += _provider_failures(campaign_dir)
            if _has_oom_evidence(campaign_dir):
                oom_evidence_campaigns.add(campaign_id)
        shard_audits.append(
            {
                "shard_id": shard_id,
                "campaign_count": len(expected_safe),
                "registration_status": "complete",
            }
        )

    if observed_campaigns != expected_campaigns:
        raise ValueError("completed shard union differs from frozen campaign union")
    slurm = _slurm_states(upstream_job_ids)
    accepted_states = {"COMPLETED", "OUT_OF_MEMORY"}
    rejected = [row for row in slurm if row["state"] not in accepted_states]
    if rejected:
        raise ValueError(f"unaccepted Slurm terminal states: {rejected[:10]}")
    oom_rows = [row for row in slurm if row["state"] == "OUT_OF_MEMORY"]
    if len(oom_evidence_campaigns) < len(oom_rows):
        raise ValueError(
            "Slurm OOM state lacks matching fail-closed protocol evidence: "
            f"slurm={len(oom_rows)}, evidence_campaigns={len(oom_evidence_campaigns)}"
        )

    payload: dict[str, Any] = {
        "schema_version": "atsolver-slurm-formal-system-terminal-gate-v1",
        "status": "passed",
        "system_id": system,
        "protocol_sha256": master["protocol_sha256"],
        "master_manifest_sha256": master["manifest_sha256"],
        "upstream_job_ids": upstream_job_ids.split(":"),
        "shard_count": len(rows),
        "campaign_count": len(observed_campaigns),
        "exact_frozen_union": True,
        "integrity_violations": [],
        "api_key_recorded": False,
        "slurm_state_counts": {
            state: sum(row["state"] == state for row in slurm)
            for state in sorted({row["state"] for row in slurm})
        },
        "protocol_oom_evidence_campaign_count": len(oom_evidence_campaigns),
        "provider_failure_count": provider_failure_count,
        "provider_failure_interpretation": (
            "ITT reliability outcome; retained without stochastic retry"
        ),
        "shards": shard_audits,
    }
    payload["audit_sha256"] = _canonical_sha256(payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-manifest", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--upstream-job-ids", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = audit(
        master_path=args.master_manifest.resolve(),
        result_root=args.result_root.resolve(),
        system=args.system,
        upstream_job_ids=args.upstream_job_ids,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

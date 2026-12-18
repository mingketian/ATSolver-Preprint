#!/usr/bin/env python3
"""Materialize memory-homogeneous campaign trees for formal Slurm retiming."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256


def _verified_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-slurm-formal-shards-v1":
        raise ValueError("unsupported formal shard manifest")
    observed = str(payload.get("manifest_sha256") or "")
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    if observed != canonical_sha256(unsigned):
        raise ValueError("formal shard manifest self-hash mismatch")
    if payload.get("status") != "frozen_before_execution":
        raise ValueError("formal shard manifest is not frozen")
    return payload


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--merged-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--system",
        action="append",
        help="prepare only this system; repeat for an audited subset (default: manifest systems)",
    )
    args = parser.parse_args(argv)

    manifest_path = args.shard_manifest.resolve()
    merged_root = args.merged_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace existing output: {output_dir}")
    manifest = _verified_manifest(manifest_path)
    manifest_systems = tuple(str(system) for system in manifest["systems"])
    selected_systems = tuple(args.system or manifest_systems)
    if len(selected_systems) != len(set(selected_systems)):
        raise ValueError("duplicate --system selection")
    if any(system not in manifest_systems for system in selected_systems):
        raise ValueError("selected system is absent from the formal shard manifest")
    canonical_selected = tuple(
        system for system in manifest_systems if system in set(selected_systems)
    )
    if selected_systems != canonical_selected:
        raise ValueError("selected systems must follow manifest order")
    completeness_path = merged_root / "COMPLETENESS_AUDIT.json"
    completeness = json.loads(completeness_path.read_text(encoding="utf-8"))
    if completeness.get("status") != "passed":
        raise ValueError("merged formal campaign completeness audit did not pass")
    if completeness.get("master_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("merged campaigns do not match the shard manifest")
    if tuple(completeness.get("selected_systems") or manifest_systems) != selected_systems:
        raise ValueError("merged completeness scope differs from requested retiming scope")

    output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    seen: dict[str, set[str]] = {system: set() for system in selected_systems}
    for tier in manifest["tiers"]:
        memory_bytes = int(tier["memory_limit_bytes"])
        tier_payload = json.loads(Path(tier["manifest_path"]).read_text(encoding="utf-8"))
        for system in selected_systems:
            tree = output_dir / system / f"memory_{memory_bytes}" / "campaigns"
            tree.mkdir(parents=True, exist_ok=True)
            copied = 0
            system_rows = [row for row in tier_payload["rows"] if str(row["system_id"]) == system]
            if not system_rows:
                raise ValueError(f"memory tier lacks system assignment: {memory_bytes}/{system}")
            for row in system_rows:
                for campaign_id in row["expected_campaign_ids"]:
                    safe_id = str(campaign_id).replace(":", "__")
                    if safe_id in seen[system]:
                        raise ValueError(f"duplicate retiming campaign assignment: {system}/{safe_id}")
                    source = merged_root / "systems" / system / "campaigns" / safe_id
                    destination = tree / safe_id
                    if not source.is_dir():
                        raise ValueError(f"merged campaign is unavailable: {source}")
                    shutil.copytree(source, destination, copy_function=_link_or_copy)
                    seen[system].add(safe_id)
                    copied += 1
            records.append(
                {
                    "system_id": system,
                    "memory_limit_bytes": memory_bytes,
                    "campaign_tree": str(tree),
                    "campaign_count": copied,
                    "source_shard_ids": [str(row["shard_id"]) for row in system_rows],
                }
            )

    expected_by_system: dict[str, set[str]] = {system: set() for system in selected_systems}
    for tier in manifest["tiers"]:
        tier_payload = json.loads(Path(tier["manifest_path"]).read_text(encoding="utf-8"))
        for row in tier_payload["rows"]:
            system = str(row["system_id"])
            if system in expected_by_system:
                expected_by_system[system].update(
                    str(value).replace(":", "__") for value in row["expected_campaign_ids"]
                )
    for system, expected in expected_by_system.items():
        if seen[system] != expected:
            raise ValueError(f"retiming trees are not an exact campaign union: {system}")

    records.sort(key=lambda row: (row["memory_limit_bytes"], row["system_id"]))
    payload = {
        "schema_version": "atsolver-slurm-retiming-trees-v1",
        "status": "prepared",
        "formal_shard_manifest_path": str(manifest_path),
        "formal_shard_manifest_sha256": manifest["manifest_sha256"],
        "completeness_audit_path": str(completeness_path),
        "completeness_audit_file_sha256": _sha256_file(completeness_path),
        "systems": list(selected_systems),
        "records": records,
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    (output_dir / "RETIMING_TREE_INDEX.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "prepared", "record_count": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

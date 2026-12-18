"""Paper320 source-manifest loader and integrity audit.

The source repository defines 320 workload-contract labels.  This module keeps
those labels byte-for-byte traceable while letting the current ATSolver runtime
materialize their underlying benchmark cases.  M and Q execution semantics are
added by the formal compatibility-plan adapter, not invented here.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.config import get_project_paths


PAPER320_SUITE = "paper320_workload_contracts"
PAPER320_EXPECTED_CASE_COUNT = 320
PAPER320_EXPECTED_BLOCK_COUNTS = {
    "paper320:M_multi_rhs": 40,
    "paper320:Q_sequence": 24,
    "paper320:R_recovery_stress": 64,
    "paper320:S_public_matrix": 96,
    "paper320:S_synthetic_single_matrix": 96,
}


def paper320_manifest_path() -> Path:
    return get_project_paths().root / "data/metadata/paper320_workload_manifest.json"


def load_paper320_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or paper320_manifest_path()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    blockers = _manifest_blockers(payload)
    if blockers:
        raise ValueError("invalid Paper320 source manifest: " + "; ".join(blockers))
    return payload


def list_paper320_workload_contract_suite(
    manifest_path: Path | None = None,
) -> list[BenchmarkCaseSpec]:
    """Return all 320 source labels as materializable benchmark case specs."""

    payload = load_paper320_manifest(manifest_path)
    public_by_path = {
        str(row["matrix_path"]): row for row in payload["public_matrix_registry"]
    }
    specs = []
    for row in payload["cases"]:
        params = dict(row.get("params", {}))
        params["metadata"] = dict(row.get("metadata", {}))
        matrix_path = params.get("matrix_path")
        if matrix_path in public_by_path:
            public = public_by_path[str(matrix_path)]
            params.update(
                {
                    "source_kind": "suite_sparse",
                    "source_uri": str(public["source_url"]),
                    "license_id": "LicenseRef-SuiteSparse-Matrix-Specific-Terms",
                    "license_notes": str(public["license_notes"]),
                    "file_sha256": str(public["sha256"]),
                }
            )
        specs.append(
            BenchmarkCaseSpec(
                case_id=str(row["case_id"]),
                generator=str(row["generator"]),
                params=params,
            )
        )
    return specs


def audit_paper320_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = path or paper320_manifest_path()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    blockers = _manifest_blockers(payload)
    public_rows = list(payload.get("public_matrix_registry", []))
    checksum_rows = []
    for row in public_rows:
        matrix_path = get_project_paths().root / str(row["matrix_path"])
        observed = _file_sha256(matrix_path) if matrix_path.is_file() else None
        expected = str(row["sha256"])
        checksum_rows.append(
            {
                "matrix_id": str(row["matrix_id"]),
                "matrix_path": str(row["matrix_path"]),
                "expected_sha256": expected,
                "observed_sha256": observed,
                "exists": matrix_path.is_file(),
                "checksum_ok": observed == expected,
            }
        )
    failed_checksums = [row["matrix_id"] for row in checksum_rows if not row["checksum_ok"]]
    if len(public_rows) != 24:
        blockers.append(f"public_matrix_count_not_24:{len(public_rows)}")
    if failed_checksums:
        blockers.append(f"public_matrix_checksum_failures:{len(failed_checksums)}")
    result = {
        "schema_version": "atsolver-paper320-source-audit-v1",
        "status": "pass" if not blockers else "fail",
        "blockers": blockers,
        "source_manifest": str(manifest_path),
        "source_manifest_file_sha256": _file_sha256(manifest_path),
        "source_manifest_canonical_sha256": _canonical_sha256(payload),
        "case_count": len(payload.get("cases", [])),
        "block_counts": dict(sorted(Counter(_source(row) for row in payload.get("cases", [])).items())),
        "public_matrix_count": len(public_rows),
        "public_matrix_checksums": checksum_rows,
        "interpretation": (
            "This verifies the imported Paper320 definitions and matrix bytes only; "
            "it is not solver-performance evidence."
        ),
    }
    result["audit_sha256"] = _canonical_sha256(result)
    return result


def _manifest_blockers(payload: dict[str, Any]) -> list[str]:
    blockers = []
    cases = list(payload.get("cases", []))
    case_ids = [str(row.get("case_id")) for row in cases]
    observed_blocks = Counter(_source(row) for row in cases)
    if payload.get("suite") != PAPER320_SUITE:
        blockers.append("suite_id_mismatch")
    if int(payload.get("case_count", -1)) != PAPER320_EXPECTED_CASE_COUNT:
        blockers.append("declared_case_count_mismatch")
    if len(cases) != PAPER320_EXPECTED_CASE_COUNT:
        blockers.append(f"case_count_not_320:{len(cases)}")
    if len(set(case_ids)) != len(case_ids):
        blockers.append("duplicate_case_ids")
    if dict(observed_blocks) != PAPER320_EXPECTED_BLOCK_COUNTS:
        blockers.append(f"block_counts_mismatch:{dict(sorted(observed_blocks.items()))}")
    if payload.get("block_counts") != PAPER320_EXPECTED_BLOCK_COUNTS:
        blockers.append("declared_block_counts_mismatch")
    if any(not row.get("generator") for row in cases):
        blockers.append("generator_missing")
    return blockers


def _source(row: dict[str, Any]) -> str:
    return str(row.get("metadata", {}).get("source", "missing"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

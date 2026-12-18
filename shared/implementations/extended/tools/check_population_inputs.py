#!/usr/bin/env python3
"""Resolve every population input before anything is run.

Adapted from the advisor's ``check_population_inputs``. A missing SuiteSparse
file or an unprepared MFEM export is worth discovering in seconds, not after
hours of partial results and a provider bill. Each distinct matrix reference is
resolved once and every failure is reported, so one pass lists everything that
has to be fetched rather than stopping at the first gap.

This runs before campaign directories exist and before any provider call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from agentic_solver.benchmark.advisor_inputs import (
    default_mfem_root,
    mfem_case_name,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256


def _suitesparse_path(root: Path, group: str, name: str) -> Path:
    return root / "mat" / group / f"{name}.mat"


def check(
    population: Path,
    suitesparse_root: Path | None,
    mfem_binary: Path | None,
    *,
    mfem_root: Path | None = None,
    checksums: dict[tuple[str, str], str] | None = None,
) -> dict:
    payload = json.loads(population.read_text(encoding="utf-8"))
    rows = payload["rows"]

    missing: list[dict[str, str]] = []
    seen: set[str] = set()
    counts = {"suite_sparse": 0, "generated_pde": 0, "synthetic": 0}
    checksum_verified = 0

    for row in rows:
        kind = row["source_kind"]
        counts[kind] = counts.get(kind, 0) + 1

        if kind == "suite_sparse":
            group, name = row["family_group"].removeprefix("suitesparse:").split("/", 1)
            key = f"suitesparse:{group}/{name}"
            if key in seen:
                continue
            seen.add(key)
            if suitesparse_root is None:
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": "no SuiteSparse root given",
                })
            elif not _suitesparse_path(suitesparse_root, group, name).is_file():
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": f"file not found at {_suitesparse_path(suitesparse_root, group, name)}",
                })
            elif checksums is not None:
                expected = checksums.get((group, name))
                path = _suitesparse_path(suitesparse_root, group, name)
                if expected is None:
                    missing.append({
                        "workload_id": row["workload_id"],
                        "input": key,
                        "reason": "no frozen checksum entry",
                    })
                elif _sha256_file(path) != expected:
                    missing.append({
                        "workload_id": row["workload_id"],
                        "input": key,
                        "reason": "file SHA-256 does not match the frozen manifest",
                    })
                else:
                    checksum_verified += 1

        elif kind == "generated_pde":
            family = str(row["mfem_family"])
            cells = int(row["mfem_cells"])
            key = f"mfem:{family}:cells={cells}"
            if key in seen:
                continue
            seen.add(key)
            if mfem_binary is None or not mfem_binary.is_file():
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": "the MFEM assembler is not built",
                })
                continue
            root = mfem_root or default_mfem_root()
            directory = root / mfem_case_name(family, cells)
            absent = [
                name
                for name in ("matrix.mtx", "rhs.txt", "metadata.json")
                if not (directory / name).is_file()
            ]
            if absent:
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": (
                        f"prepared MFEM export is missing {absent} under {directory}"
                    ),
                })
                continue
            expected_files = dict(row.get("prepared_input") or {})
            file_keys = {
                "matrix.mtx": "matrix_sha256",
                "rhs.txt": "rhs_sha256",
                "metadata.json": "metadata_sha256",
            }
            if not all(expected_files.get(key) for key in file_keys.values()):
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": "population has no complete prepared MFEM hashes",
                })
                continue
            mismatched = [
                filename
                for filename, hash_key in file_keys.items()
                if _sha256_file(directory / filename) != expected_files[hash_key]
            ]
            if mismatched:
                missing.append({
                    "workload_id": row["workload_id"],
                    "input": key,
                    "reason": f"prepared MFEM SHA-256 mismatch: {mismatched}",
                })

    result = {
        "population": str(population),
        "case_count": len(rows),
        "distinct_inputs": len(seen),
        "source_counts": counts,
        "missing_count": len(missing),
        "checksum_verified_count": checksum_verified,
        "missing": missing[:40],
        "status": "ready" if not missing else "inputs_missing",
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument(
        "--suitesparse-root",
        type=Path,
        default=(
            Path(os.environ["ATSOLVER_SUITESPARSE_ROOT"])
            if os.environ.get("ATSOLVER_SUITESPARSE_ROOT")
            else None
        ),
    )
    parser.add_argument(
        "--mfem-binary",
        type=Path,
        default=Path(".native-deps/mfem-4.8/install/autopcg/bin/atsolver-mfem-assemble"),
    )
    parser.add_argument("--mfem-root", type=Path, default=default_mfem_root())
    parser.add_argument(
        "--checksums",
        type=Path,
        default=Path(
            "study/four_contributions_v3/population/"
            "matrix_checksums.candidate.json"
        ),
    )
    args = parser.parse_args(argv)

    checksum_payload = json.loads(args.checksums.read_text(encoding="utf-8"))
    expected_checksum_hash = checksum_payload.get("candidate_sha256")
    unsigned_checksums = {
        key: value
        for key, value in checksum_payload.items()
        if key != "candidate_sha256"
    }
    if expected_checksum_hash != canonical_sha256(unsigned_checksums):
        raise SystemExit("matrix checksum manifest self-hash mismatch")
    checksums = {
        (str(row["group"]), str(row["name"])): str(row["sha256"])
        for row in checksum_payload["matrices"]
    }
    result = check(
        args.population,
        args.suitesparse_root,
        args.mfem_binary,
        mfem_root=args.mfem_root,
        checksums=checksums,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ready" else 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

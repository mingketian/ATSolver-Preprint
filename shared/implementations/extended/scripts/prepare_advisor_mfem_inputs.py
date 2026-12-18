#!/usr/bin/env python3
"""Assemble, verify, and hash the six advisor-selected MFEM inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from scipy.io import mmread

from agentic_solver.benchmark.advisor_inputs import (
    default_mfem_executable,
    default_mfem_root,
    prepare_mfem_case,
)
from agentic_solver.formal_protocol.advisor_population import (
    advisor_population_violations,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--population",
        type=Path,
        default=Path(
            "study/four_contributions_v3/population/"
            "research_v1.population.candidate.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mfem-root", type=Path, default=default_mfem_root())
    parser.add_argument(
        "--mfem-executable", type=Path, default=default_mfem_executable()
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.population.read_text(encoding="utf-8"))
    violations = advisor_population_violations(
        payload, allowed_statuses={"candidate", "ready_for_review"}
    )
    if violations:
        raise SystemExit("advisor population is invalid: " + ";".join(violations))
    prepared = prepare_population(
        payload,
        output_root=args.mfem_root.resolve(),
        executable=args.mfem_executable.resolve(),
    )
    output = (args.output or args.population).resolve()
    atomic_write_json(output, prepared)
    print(
        json.dumps(
            {
                "status": "advisor_mfem_inputs_prepared",
                "population": str(output),
                "population_candidate_sha256": prepared["candidate_sha256"],
                "mfem_case_count": len(
                    [row for row in prepared["rows"] if row["generator"] == "mfem_assembly"]
                ),
                "freeze_blockers": prepared["freeze_blockers"],
            },
            sort_keys=True,
        )
    )
    return 0


def prepare_population(
    payload: dict[str, Any], *, output_root: Path, executable: Path
) -> dict[str, Any]:
    """Return a newly signed population only after exact MFEM verification."""

    prepared = deepcopy(payload)
    for row in prepared["rows"]:
        if row.get("generator") != "mfem_assembly":
            continue
        family = str(row["mfem_family"])
        cells = int(row["mfem_cells"])
        directory = prepare_mfem_case(
            family=family,
            cells=cells,
            output_root=output_root,
            executable=executable,
        )
        matrix = mmread(directory / "matrix.mtx", spmatrix=True).tocsr()
        shape = [int(value) for value in matrix.shape]
        nnz = int(matrix.nnz)
        if row.get("shape") is not None and row.get("shape") != shape:
            raise ValueError(f"MFEM shape drift for {row['workload_id']}")
        if row.get("nnz") is not None and row.get("nnz") != nnz:
            raise ValueError(f"MFEM nnz drift for {row['workload_id']}")
        row.update(
            {
                "shape": shape,
                "stored_nnz": nnz,
                "nnz": nnz,
                "numerical_nnz": nnz,
                "prepared_input": {
                    "generator": "atsolver-mfem-assemble-v1",
                    "mfem_version": "4.8",
                    "matrix_sha256": _sha256_file(directory / "matrix.mtx"),
                    "rhs_sha256": _sha256_file(directory / "rhs.txt"),
                    "metadata_sha256": _sha256_file(directory / "metadata.json"),
                },
                "freeze_blockers": [
                    value
                    for value in row.get("freeze_blockers", [])
                    if value != "mfem_assembly_not_built"
                ],
            }
        )
    prepared["freeze_blockers"] = sorted(
        {
            str(blocker)
            for row in prepared["rows"]
            for blocker in row.get("freeze_blockers", [])
        }
    )
    prepared["mfem_input_preparation"] = {
        "status": "complete",
        "generator": "atsolver-mfem-assemble-v1",
        "mfem_version": "4.8",
        "case_count": len(
            [row for row in prepared["rows"] if row["generator"] == "mfem_assembly"]
        ),
    }
    prepared.pop("candidate_sha256", None)
    prepared["candidate_sha256"] = canonical_sha256(prepared)
    violations = advisor_population_violations(
        prepared, allowed_statuses={"candidate", "ready_for_review"}
    )
    if violations:
        raise ValueError("prepared advisor population is invalid: " + ";".join(violations))
    return prepared


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

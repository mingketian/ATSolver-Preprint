#!/usr/bin/env python3
"""Convert the advisor's population CSV into this repository's manifest format.

The advisor's runner keeps one row per workload with the contract inline. This
repository keeps a population manifest whose rows carry provenance, licensing
and matrix identity, and a separate campaign plan that binds contracts. The
conversion preserves the two fields the analysis depends on:

``base_problem_id`` becomes the resampling unit and ``family_id`` the provenance
group, because Section 3.9 resamples provenance groups before workloads and
Section 3.2 forbids splitting a provenance group across partitions. Getting
these wrong would silently widen or narrow every confidence interval.

Matrix bytes are not fetched here. The manifest records the SuiteSparse group
and name; ``scripts/fetch_suitesparse.py`` retrieves and checksums them.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from agentic_solver.formal_protocol.manifest import canonical_sha256

SUITESPARSE_LICENSE = "LicenseRef-SuiteSparse-Matrix-Specific-Terms"
MFEM_LICENSE = "BSD-3-Clause"


def _parse_ref(ref: str) -> tuple[str, dict[str, str]]:
    """Split ``suitesparse:group=X,name=Y`` into its kind and fields."""

    kind, _, rest = ref.partition(":")
    fields: dict[str, str] = {}
    for part in rest.split(","):
        key, _, value = part.partition("=")
        if key:
            fields[key.strip()] = value.strip()
    return kind.strip(), fields


def _row(csv_row: dict[str, str], shapes: dict[tuple[str, str], dict[str, str]]) -> dict:
    kind, fields = _parse_ref(csv_row["matrix_ref"])
    workload_id = csv_row["workload_id"]

    if kind == "suitesparse":
        group, name = fields["group"], fields["name"]
        shape_row = shapes.get((group, name), {})
        rows = int(shape_row.get("rows") or 0)
        cols = int(shape_row.get("cols") or 0)
        nnz = int(shape_row.get("nnz") or 0)
        return {
            "workload_id": workload_id,
            "family_id": csv_row["family_id"],
            "family_group": f"suitesparse:{group}/{name}",
            "base_problem_id": csv_row["base_problem_id"],
            "generator": "matrix_market",
            "source_kind": "suite_sparse",
            "external_collection": group.lower(),
            "source_uri": f"https://sparse.tamu.edu/{group}/{name}",
            "license_id": SUITESPARSE_LICENSE,
            "shape": [rows, cols],
            "stored_nnz": nnz,
            "nnz": nnz,
            "numerical_nnz": nnz,
            "nnz_semantics": (
                "stored_entries; numerical_nnz excludes explicit numerical zeros"
            ),
            "posdef": (shape_row.get("posdef") or "").strip().lower() in {"1", "true", "yes"},
            "suitesparse_kind": shape_row.get("kind"),
            "relative_path": shape_row.get("relative_path"),
            "split": csv_row["split"],
            "rhs_source_kind": "synthetic",
            "rhs_protocol": {
                "construction": "seeded_gaussian",
                "seed": int(csv_row["rhs_seed"]),
                "count": int(csv_row["rhs_count"]),
                "application_rhs_claim_allowed": False,
            },
            "declared_contract": {
                "regime": csv_row["regime"],
                "relative_tolerance": float(csv_row["relative_tolerance"]),
                "proposal_budget": int(csv_row["proposal_budget"]),
                "execution_budget": int(csv_row["execution_budget"]),
                "per_action_timeout_sec": (
                    float(csv_row["per_action_timeout_sec"])
                    if csv_row.get("per_action_timeout_sec")
                    else None
                ),
                "peak_memory_bytes": int(csv_row["peak_memory_bytes"]),
            },
            "evidence_tier": csv_row["evidence_tier"],
            "provenance_notes": [
                f"matrix_origin=suitesparse_{group}_{name}",
                "screened_by=advisor_native_registry_probe_20260908",
            ],
            "freeze_blockers": [],
        }

    if kind == "mfem":
        family = fields.get("family", "unknown")
        cells = fields.get("cells", "0")
        return {
            "workload_id": workload_id,
            "family_id": csv_row["family_id"],
            "family_group": f"mfem:{family}",
            "base_problem_id": csv_row["base_problem_id"],
            "generator": "mfem_assembly",
            "source_kind": "generated_pde",
            "external_collection": "mfem",
            "source_uri": "https://mfem.org",
            "license_id": MFEM_LICENSE,
            "shape": None,
            "stored_nnz": None,
            "nnz": None,
            "numerical_nnz": None,
            "nnz_semantics": "assembled_at_build_time",
            "mfem_family": family,
            "mfem_cells": int(cells),
            "split": csv_row["split"],
            "rhs_source_kind": "synthetic",
            "rhs_protocol": {
                "construction": "seeded_gaussian",
                "seed": int(csv_row["rhs_seed"]),
                "count": int(csv_row["rhs_count"]),
                "application_rhs_claim_allowed": False,
            },
            "declared_contract": {
                "regime": csv_row["regime"],
                "relative_tolerance": float(csv_row["relative_tolerance"]),
                "proposal_budget": int(csv_row["proposal_budget"]),
                "execution_budget": int(csv_row["execution_budget"]),
                "per_action_timeout_sec": (
                    float(csv_row["per_action_timeout_sec"])
                    if csv_row.get("per_action_timeout_sec")
                    else None
                ),
                "peak_memory_bytes": int(csv_row["peak_memory_bytes"]),
            },
            "evidence_tier": csv_row["evidence_tier"],
            "provenance_notes": [
                f"matrix_origin=mfem_{family}_cells{cells}",
                "requires=scripts/build_mfem_assembly.sh",
            ],
            "freeze_blockers": ["mfem_assembly_not_built"],
        }

    # The development split uses synthetic generators whose parameters live in
    # the ref itself. They never enter research results — they feed the E2
    # placebo bank and smoke tests — so no external provenance applies.
    return {
        "workload_id": workload_id,
        "family_id": csv_row["family_id"],
        "family_group": f"synthetic:{kind}",
        "base_problem_id": csv_row["base_problem_id"],
        "generator": kind,
        "generator_params": {
            key: (int(value) if value.lstrip("-").isdigit() else
                  float(value) if value.replace(".", "", 1).lstrip("-").isdigit() else value)
            for key, value in fields.items()
        },
        "source_kind": "synthetic",
        "external_collection": None,
        "source_uri": None,
        "license_id": None,
        "shape": None,
        "stored_nnz": None,
        "nnz": None,
        "numerical_nnz": None,
        "nnz_semantics": "generated_at_build_time",
        "split": csv_row["split"],
        "rhs_source_kind": "synthetic",
        "rhs_protocol": {
            "construction": "seeded_gaussian",
            "seed": int(csv_row["rhs_seed"]),
            "count": int(csv_row["rhs_count"]),
            "application_rhs_claim_allowed": False,
        },
        "declared_contract": {
            "regime": csv_row["regime"],
            "relative_tolerance": float(csv_row["relative_tolerance"]),
            "proposal_budget": int(csv_row["proposal_budget"]),
            "execution_budget": int(csv_row["execution_budget"]),
            "per_action_timeout_sec": (
                float(csv_row["per_action_timeout_sec"])
                if csv_row.get("per_action_timeout_sec")
                else None
            ),
            "peak_memory_bytes": int(csv_row["peak_memory_bytes"]),
        },
        "evidence_tier": csv_row["evidence_tier"],
        "provenance_notes": [
            f"matrix_origin=synthetic_{kind}",
            "development_only=never_enters_research_results",
        ],
        "freeze_blockers": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--suitesparse-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--population-id", required=True)
    args = parser.parse_args(argv)

    shapes: dict[tuple[str, str], dict[str, str]] = {}
    with args.suitesparse_manifest.open(encoding="utf-8") as handle:
        for entry in csv.DictReader(handle):
            shapes[(entry["group"], entry["name"])] = entry

    with args.population.open(encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))

    rows = [_row(entry, shapes) for entry in source_rows]

    # Provenance groups are what the bootstrap resamples, so a family that
    # straddles two splits would leak between partitions.
    by_family: dict[str, set[str]] = {}
    for row in rows:
        by_family.setdefault(row["family_id"], set()).add(row["split"])
    leakage = sorted(name for name, splits in by_family.items() if len(splits) > 1)

    payload = {
        "schema_version": "atsolver-advisor-population-v1",
        "population_id": args.population_id,
        "source_csv": args.population.name,
        "status": "candidate",
        "case_count": len(rows),
        "family_group_count": len(by_family),
        "base_problem_count": len({row["base_problem_id"] for row in rows}),
        "split_counts": {
            split: sum(1 for row in rows if row["split"] == split)
            for split in sorted({row["split"] for row in rows})
        },
        "split_leakage": leakage,
        "generator_counts": {
            gen: sum(1 for row in rows if row["generator"] == gen)
            for gen in sorted({row["generator"] for row in rows})
        },
        "freeze_blockers": sorted({b for row in rows for b in row["freeze_blockers"]}),
        "rows": rows,
    }
    payload["candidate_sha256"] = canonical_sha256(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "case_count": payload["case_count"],
                "family_groups": payload["family_group_count"],
                "base_problems": payload["base_problem_count"],
                "splits": payload["split_counts"],
                "generators": payload["generator_counts"],
                "split_leakage": leakage,
                "freeze_blockers": payload["freeze_blockers"],
                "candidate_sha256": payload["candidate_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

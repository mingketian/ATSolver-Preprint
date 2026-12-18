"""Validation and provenance adapters for the advisor's compact populations."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256

ADVISOR_POPULATION_SCHEMA = "atsolver-advisor-population-v1"


def is_advisor_population(payload: dict[str, Any]) -> bool:
    return payload.get("schema_version") == ADVISOR_POPULATION_SCHEMA


def advisor_population_identity_sha256(payload: dict[str, Any]) -> str:
    violations = advisor_population_violations(
        payload,
        allowed_statuses={"candidate", "ready_for_review", "frozen"},
    )
    structural = [
        value
        for value in violations
        if not value.startswith("population_status_not_allowed:")
    ]
    if structural:
        raise ValueError(";".join(structural))
    return str(
        payload["artifact_sha256"]
        if payload.get("status") == "frozen"
        else payload["candidate_sha256"]
    )


def advisor_population_violations(
    payload: dict[str, Any], *, allowed_statuses: set[str]
) -> list[str]:
    violations: list[str] = []
    if not is_advisor_population(payload):
        return ["unsupported_advisor_population_schema"]
    status = str(payload.get("status") or "")
    if status not in allowed_statuses:
        violations.append(f"population_status_not_allowed:{status}")
    identity_field = "artifact_sha256" if status == "frozen" else "candidate_sha256"
    unsigned = {key: value for key, value in payload.items() if key != identity_field}
    if payload.get(identity_field) != canonical_sha256(unsigned):
        violations.append("advisor_population_hash_mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        return sorted(set([*violations, "advisor_population_rows_empty"]))
    required = {
        "workload_id",
        "base_problem_id",
        "family_id",
        "family_group",
        "generator",
        "split",
        "declared_contract",
        "rhs_protocol",
    }
    workload_ids: list[str] = []
    base_ids: list[str] = []
    family_ids: list[str] = []
    generators: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not required.issubset(row):
            violations.append(f"advisor_population_row_invalid:{index}")
            continue
        workload_ids.append(str(row["workload_id"]))
        base_ids.append(str(row["base_problem_id"]))
        family_ids.append(str(row["family_id"]))
        generators[str(row["generator"])] += 1
        splits[str(row["split"])] += 1
        contract = row.get("declared_contract")
        rhs = row.get("rhs_protocol")
        if not isinstance(contract, dict) or contract.get("regime") != "S":
            violations.append(f"advisor_contract_invalid:{index}")
        if (
            not isinstance(rhs, dict)
            or rhs.get("construction") != "seeded_gaussian"
            or rhs.get("count") != 1
            or not isinstance(rhs.get("seed"), int)
        ):
            violations.append(f"advisor_rhs_protocol_invalid:{index}")
        if status == "frozen" and row.get("freeze_blockers"):
            violations.append(f"advisor_frozen_row_has_blockers:{index}")
        if status == "frozen" and row.get("generator") == "mfem_assembly":
            prepared = dict(row.get("prepared_input") or {})
            hashes = [
                prepared.get(key)
                for key in (
                    "matrix_sha256",
                    "rhs_sha256",
                    "metadata_sha256",
                )
            ]
            if not all(
                isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for value in hashes
            ):
                violations.append(f"advisor_frozen_mfem_hashes_missing:{index}")
            if row.get("shape") is None or row.get("nnz") is None:
                violations.append(f"advisor_frozen_mfem_dimensions_missing:{index}")
    if len(set(workload_ids)) != len(workload_ids):
        violations.append("advisor_duplicate_workload_id")
    if len(set(base_ids)) != len(base_ids):
        violations.append("advisor_duplicate_base_problem_id")
    if payload.get("case_count") != len(rows):
        violations.append("advisor_case_count_mismatch")
    if payload.get("base_problem_count") != len(set(base_ids)):
        violations.append("advisor_base_problem_count_mismatch")
    if payload.get("family_group_count") != len(set(family_ids)):
        violations.append("advisor_family_group_count_mismatch")
    if dict(sorted(generators.items())) != payload.get("generator_counts"):
        violations.append("advisor_generator_counts_mismatch")
    if dict(sorted(splits.items())) != payload.get("split_counts"):
        violations.append("advisor_split_counts_mismatch")
    if payload.get("split_leakage") != []:
        violations.append("advisor_split_leakage_declared")
    if status == "frozen" and payload.get("freeze_blockers"):
        violations.append("advisor_frozen_population_has_blockers")
    if status == "frozen" and not payload.get("source_candidate_sha256"):
        violations.append("advisor_frozen_population_source_candidate_missing")
    return sorted(set(violations))


def advisor_family_sha256(row: dict[str, Any]) -> str:
    return canonical_sha256({"family_id": str(row["family_id"])})


def advisor_source_sha256(row: dict[str, Any]) -> str:
    return canonical_sha256(
        {
            "population_id": str(row.get("population_id") or ""),
            "base_problem_id": str(row["base_problem_id"]),
            "workload_id": str(row["workload_id"]),
        }
    )


def advisor_plan_split(row: dict[str, Any], *, purpose: str) -> str:
    split = str(row["split"])
    if split == "main":
        return "formal_evaluation"
    if split == "development" and purpose == "experience_corpus_build":
        return "experience_corpus"
    if split == "development":
        return "development"
    return split


__all__ = [
    "ADVISOR_POPULATION_SCHEMA",
    "advisor_family_sha256",
    "advisor_plan_split",
    "advisor_population_identity_sha256",
    "advisor_population_violations",
    "advisor_source_sha256",
    "is_advisor_population",
]

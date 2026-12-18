"""Derive one executable formal plan and population from the unified dataset."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any, Literal

from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    EXTERNAL_SOURCE_KINDS,
    _connected_split_groups,
    _materialize_row,
)
from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan, FormalWorkloadPlan


def verify_unified_benchmark_dataset(dataset: dict[str, Any]) -> bool:
    expected = dataset.get("dataset_sha256")
    unsigned = {key: value for key, value in dataset.items() if key != "dataset_sha256"}
    return (
        dataset.get("status") == "pass"
        and isinstance(expected, str)
        and expected == canonical_sha256(unsigned)
    )


def build_unified_benchmark_campaign_plan(
    *,
    dataset: dict[str, Any],
    template_plan: FormalCampaignPlan,
    dataset_path: str,
) -> FormalCampaignPlan:
    """Build the complete S/M/Q execution view using the template implementation."""
    return build_unified_benchmark_execution_view(
        dataset=dataset,
        template_plan=template_plan,
        dataset_path=dataset_path,
        regimes=("S", "M", "Q"),
        protocol_sha256=template_plan.protocol_sha256,
        plan_id="atsolver-final-unified-smq-candidate",
        purpose="formal_evaluation",
        analysis_revision="formal-analysis-v7-unified-smq",
    )


def build_unified_benchmark_execution_view(
    *,
    dataset: dict[str, Any],
    template_plan: FormalCampaignPlan,
    dataset_path: str,
    regimes: tuple[str, ...],
    protocol_sha256: str,
    plan_id: str,
    purpose: Literal[
        "development_pilot", "experience_corpus_build", "formal_evaluation"
    ],
    analysis_revision: str,
) -> FormalCampaignPlan:
    """Bind an exact dataset view to an execution implementation.

    Dataset identity and execution identity are intentionally independent: a
    code fix must produce a new plan hash without silently changing benchmark
    descriptors.
    """
    if not verify_unified_benchmark_dataset(dataset):
        raise ValueError("unified benchmark dataset is not valid and hash-bound")
    if not re.fullmatch(r"[0-9a-f]{64}", protocol_sha256):
        raise ValueError("execution protocol_sha256 must be canonical")
    selected_regimes = tuple(dict.fromkeys(regimes))
    if not selected_regimes or any(
        regime not in {"S", "M", "Q"} for regime in selected_regimes
    ):
        raise ValueError("execution view regimes must be a non-empty subset of S/M/Q")

    workload_plans: list[FormalWorkloadPlan] = []
    descriptor_ids: list[str] = []
    main_contract_workload_ids: list[str] = []
    sensitivity_workload_ids: list[str] = []
    requested_sensitivity_source_ids = set(
        template_plan.evaluation_panel.get("contract_sensitivity_workload_ids", [])
    )
    for regime in selected_regimes:
        for descriptor in dataset["regimes"][regime]["canonical_descriptors"]:
            descriptor_ids.append(str(descriptor["canonical_id"]))
            workload_plan = FormalWorkloadPlan.model_validate(
                descriptor["canonical_workload_plan"]
            )
            workload_plans.append(workload_plan)
            if descriptor["preferred_source_collection"] == "main113":
                main_contract_workload_ids.append(workload_plan.workload.workload_id)
            if any(
                alias["source_collection"] == "main113"
                and alias["source_workload_id"] in requested_sensitivity_source_ids
                for alias in descriptor["source_aliases"]
            ):
                sensitivity_workload_ids.append(workload_plan.workload.workload_id)
    if len(descriptor_ids) != len(set(descriptor_ids)):
        raise ValueError("unified benchmark plan would contain duplicate descriptors")
    expected_count = sum(
        int(dataset["summary"]["regime_canonical_descriptor_counts"][regime])
        for regime in selected_regimes
    )
    if len(workload_plans) != expected_count:
        raise ValueError("unified benchmark plan does not cover every canonical descriptor")

    evaluation_metadata = {
        "benchmark_id": dataset["benchmark_id"],
        "benchmark_dataset_path": dataset_path,
        "benchmark_dataset_sha256": dataset["dataset_sha256"],
        "benchmark_dataset_construction_protocol_sha256": dataset.get("protocol_sha256"),
        "classification": list(selected_regimes),
        "canonical_descriptor_count": expected_count,
        "source_label_count": int(dataset["summary"]["source_label_count"]),
        "source_collections_are_provenance_aliases_only": True,
        "deduplicate_complete_descriptors": True,
        "incumbent_noise_margin_policy": "disabled_zero",
        "contract_sensitivity_workload_ids": sorted(sensitivity_workload_ids),
        "canonical_contract_workload_ids": sorted(main_contract_workload_ids),
        "preserve_source_contracts_outside_canonical_ids": True,
    }
    return bind_campaign_plan(
        template_plan.model_copy(
            update={
                "plan_id": plan_id,
                "status": "draft",
                "purpose": purpose,
                "protocol_sha256": protocol_sha256,
                "workloads": workload_plans,
                "evaluation_panel": evaluation_metadata,
                "analysis_revision": analysis_revision,
                "artifact_bindings": None,
                "plan_sha256": None,
            }
        )
    )


def build_unified_benchmark_population(
    dataset: dict[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    """Materialize every source row while canonical descriptors execute only once."""

    if not verify_unified_benchmark_dataset(dataset):
        raise ValueError("unified benchmark dataset is not valid and hash-bound")
    rows: dict[str, dict[str, Any]] = {}
    conflicts: list[str] = []
    for regime in ("S", "M", "Q"):
        for descriptor in dataset["regimes"][regime]["canonical_descriptors"]:
            for alias in descriptor["source_aliases"]:
                item = alias["source_workload_plan"]
                workload = item["workload"]
                specs = workload["case_specs"]
                provenance = workload.get("provenance_sha256s", [])
                if provenance and len(provenance) != len(specs):
                    conflicts.append(f"misaligned_provenance:{alias['source_alias_id']}")
                    continue
                for index, spec in enumerate(specs):
                    provenance_id = (
                        provenance[index]
                        if provenance
                        else canonical_sha256(
                            {"generator": spec["generator"], "params": spec.get("params", {})}
                        )
                    )
                    normalized_spec = {
                        "case_id": spec.get("case_id"),
                        "generator": spec["generator"],
                        "params": copy.deepcopy(spec.get("params", {})),
                    }
                    existing = rows.get(provenance_id)
                    if existing is not None and existing["benchmark_spec"] != normalized_spec:
                        conflicts.append(f"provenance_payload_conflict:{provenance_id}")
                        continue
                    materialized = _materialize_row(
                        spec=BenchmarkCaseSpec.model_validate(normalized_spec),
                        repo_root=repo_root,
                    )
                    if materialized["benchmark_spec_sha256"] != provenance_id:
                        conflicts.append(f"provenance_materialization_mismatch:{provenance_id}")
                        continue
                    materialized["split"] = "formal_evaluation"
                    materialized["source_alias_ids"] = []
                    materialized["canonical_descriptor_ids"] = []
                    row = rows.setdefault(
                        provenance_id,
                        materialized,
                    )
                    row["source_alias_ids"].append(alias["source_alias_id"])
                    row["canonical_descriptor_ids"].append(descriptor["canonical_id"])

    output_rows: list[dict[str, Any]] = []
    for _, row in sorted(rows.items()):
        row["source_alias_ids"] = sorted(set(row["source_alias_ids"]))
        row["canonical_descriptor_ids"] = sorted(set(row["canonical_descriptor_ids"]))
        output_rows.append(row)
    split_groups = _connected_split_groups(output_rows) if output_rows else {}
    for index, row in enumerate(output_rows):
        row["split_group"] = split_groups[index]

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in output_rows:
        matrix_groups[str(row["matrix_sha256"])].append(str(row["workload_id"]))
    duplicate_groups = [sorted(ids) for ids in matrix_groups.values() if len(ids) > 1]
    external_rows = [
        row for row in output_rows if row["source_kind"] in EXTERNAL_SOURCE_KINDS
    ]
    blockers = sorted(
        {
            blocker
            for row in output_rows
            for blocker in row.get("freeze_blockers", [])
        }
        | set(conflicts)
    )
    payload: dict[str, Any] = {
        "schema_version": "atsolver-unified-smq-population-v2",
        "status": "pass" if not blockers else "fail",
        "freeze_blockers": blockers,
        "benchmark_dataset_sha256": dataset["dataset_sha256"],
        "case_count": len(output_rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": dict(Counter(row["split"] for row in output_rows)),
        "family_group_count": len({row["family_group"] for row in output_rows}),
        "split_group_count": len(set(split_groups.values())),
        "rows": output_rows,
        "duplicate_matrix_groups": duplicate_groups,
        "split_leakage": [],
        "external_validity_summary": {
            "source_kind_counts": dict(
                sorted(Counter(row["source_kind"] for row in output_rows).items())
            ),
            "formal_evaluation_matrix_count": len(
                {row["matrix_sha256"] for row in external_rows}
            ),
            "formal_evaluation_family_count": len(
                {row["family_group"] for row in external_rows}
            ),
            "formal_evaluation_collection_count": len(
                {
                    row["external_collection"]
                    for row in external_rows
                    if row.get("external_collection")
                }
            ),
            "formal_evaluation_source_kinds": sorted(
                {row["source_kind"] for row in external_rows}
            ),
        },
        "external_validity_requirements": {
            "status": "ready_for_review",
            "minimum_formal_evaluation_matrices": 40,
            "minimum_formal_evaluation_families": 20,
            "family_definition": (
                "connected source-family/matrix groups; aliases and nested contracts are not "
                "independent base problems"
            ),
            "required_source_kinds": ["suite_sparse"],
            "note": (
                "Outcome-blind requirements inherited from the reviewed formal submission "
                "population; source labels remain provenance views only."
            ),
        },
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload

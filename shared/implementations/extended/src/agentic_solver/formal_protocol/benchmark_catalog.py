"""Build the single executable S/M/Q benchmark dataset."""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan, FormalWorkloadPlan


def build_unified_benchmark_dataset(
    *,
    source_plan_paths: list[tuple[str, Path]],
) -> dict[str, Any]:
    """Merge every source workload into one deduplicated S/M/Q dataset.

    Source collections are provenance aliases only. A workload descriptor is
    stored once according to its complete numerical input and contract, while
    every original source label remains attached to that canonical record.
    """

    if not source_plan_paths:
        raise ValueError("at least one source plan is required")
    source_ids = [source_id for source_id, _ in source_plan_paths]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("source plan identifiers must be unique")

    plans = [
        (
            source_id,
            path,
            FormalCampaignPlan.model_validate(json.loads(path.read_text(encoding="utf-8"))),
        )
        for source_id, path in source_plan_paths
    ]
    canonical: dict[str, dict[str, Any]] = {}
    source_summaries: list[dict[str, Any]] = []
    source_alias_keys: list[str] = []
    protocol_hashes = {plan.protocol_sha256 for _, _, plan in plans}

    for source_id, path, plan in plans:
        regime_counts: Counter[str] = Counter()
        source_descriptor_ids: list[str] = []
        source_workload_ids: list[str] = []
        for item in plan.workloads:
            item_payload = item.model_dump(mode="json")
            workload_payload = item_payload["workload"]
            descriptor_payload = _formal_descriptor_payload(workload_payload)
            numerical_input_payload = _numerical_input_payload(workload_payload)
            matrix_sequence_payload = _matrix_sequence_payload(workload_payload)
            descriptor_id = canonical_sha256(descriptor_payload)
            numerical_task_id = canonical_sha256(numerical_input_payload)
            base_problem_id = canonical_sha256(matrix_sequence_payload)
            regime = str(workload_payload["contract"]["regime"])
            regime_counts[regime] += 1
            source_descriptor_ids.append(descriptor_id)
            source_workload_ids.append(str(workload_payload["workload_id"]))

            row = canonical.setdefault(
                descriptor_id,
                _canonical_row(
                    descriptor_id=descriptor_id,
                    descriptor_payload=descriptor_payload,
                    numerical_task_id=numerical_task_id,
                    base_problem_id=base_problem_id,
                    numerical_input_payload=numerical_input_payload,
                    matrix_sequence_payload=matrix_sequence_payload,
                    canonical_workload_plan=_canonical_workload_plan(
                        item_payload=item_payload,
                        descriptor_id=descriptor_id,
                        regime=regime,
                    ),
                    preferred_source_collection=source_id,
                ),
            )
            alias_key = f"{source_id}:{workload_payload['workload_id']}"
            source_alias_keys.append(alias_key)
            row["source_aliases"].append(
                {
                    "source_alias_id": alias_key,
                    "source_collection": source_id,
                    "source_plan_id": plan.plan_id,
                    "source_plan_sha256": plan.plan_sha256,
                    "source_workload_id": workload_payload["workload_id"],
                    "research_questions": item_payload["research_questions"],
                    "source_workload_plan_sha256": canonical_sha256(item_payload),
                    "source_workload_plan": item_payload,
                }
            )

        source_summaries.append(
            {
                "source_collection": source_id,
                "path": str(path),
                "plan_id": plan.plan_id,
                "plan_sha256": plan.plan_sha256,
                "protocol_sha256": plan.protocol_sha256,
                "source_label_count": len(plan.workloads),
                "canonical_descriptor_count_within_source": len(set(source_descriptor_ids)),
                "collapsed_alias_count_within_source": len(source_descriptor_ids)
                - len(set(source_descriptor_ids)),
                "regime_source_label_counts": dict(sorted(regime_counts.items())),
                "declared_source_metadata": plan.evaluation_panel,
                "duplicate_source_workload_ids": _duplicates(source_workload_ids),
            }
        )

    rows = sorted(canonical.values(), key=lambda row: (row["regime"], row["canonical_id"]))
    for row in rows:
        row["source_aliases"] = sorted(
            row["source_aliases"], key=lambda item: item["source_alias_id"]
        )

    base_problems = _hierarchical_base_problems(rows)
    base_by_id = {row["base_problem_id"]: row for row in base_problems}
    descriptors_by_regime: dict[str, list[dict[str, Any]]] = {
        regime: [row for row in rows if row["regime"] == regime]
        for regime in ("S", "M", "Q")
    }
    regimes: dict[str, dict[str, Any]] = {}
    for regime, descriptors in descriptors_by_regime.items():
        task_ids = sorted({str(row["numerical_task_id"]) for row in descriptors})
        base_ids = sorted({str(row["base_problem_id"]) for row in descriptors})
        regimes[regime] = {
            "source_label_count": sum(len(row["source_aliases"]) for row in descriptors),
            "canonical_descriptor_count": len(descriptors),
            "canonical_numerical_task_count": len(task_ids),
            "canonical_base_problem_count": len(base_ids),
            "base_problem_ids": base_ids,
            "numerical_task_ids": task_ids,
            "canonical_descriptors": descriptors,
        }

    source_label_count = len(source_alias_keys)
    canonical_descriptor_count = len(rows)
    numerical_task_count = sum(
        len(row["numerical_tasks"]) for row in base_problems
    )
    cross_regime_base_ids = sorted(
        base_id for base_id, row in base_by_id.items() if len(row["regimes"]) > 1
    )
    blockers = _integrity_blockers(
        rows=rows,
        source_summaries=source_summaries,
        source_alias_keys=source_alias_keys,
        protocol_hashes=protocol_hashes,
    )
    payload: dict[str, Any] = {
        "schema_version": "atsolver-unified-smq-benchmark-v1",
        "benchmark_id": "atsolver-final-unified-smq-20260815",
        "status": "pass" if not blockers else "fail",
        "blockers": blockers,
        "summary": {
            "source_label_count": source_label_count,
            "canonical_descriptor_count": canonical_descriptor_count,
            "source_alias_labels_collapsed": source_label_count - canonical_descriptor_count,
            "canonical_numerical_task_count": numerical_task_count,
            "canonical_base_problem_count": len(base_problems),
            "cross_regime_base_problem_count": len(cross_regime_base_ids),
            "regime_source_label_counts": {
                regime: int(regimes[regime]["source_label_count"])
                for regime in ("S", "M", "Q")
            },
            "regime_canonical_descriptor_counts": {
                regime: int(regimes[regime]["canonical_descriptor_count"])
                for regime in ("S", "M", "Q")
            },
            "regime_canonical_numerical_task_counts": {
                regime: int(regimes[regime]["canonical_numerical_task_count"])
                for regime in ("S", "M", "Q")
            },
            "regime_canonical_base_problem_counts": {
                regime: int(regimes[regime]["canonical_base_problem_count"])
                for regime in ("S", "M", "Q")
            },
            "sampling_unit_for_generalization": "base_problem_id",
            "execution_unit": "numerical_task_id",
            "matched_contract_unit": "canonical_descriptor_id",
            "classification_rule": "Every executable descriptor belongs to exactly one of S, M, or Q.",
            "deduplication_rule": (
                "Identical complete numerical-input and contract descriptors execute once; "
                "all original labels remain source aliases on that record."
            ),
        },
        "protocol_sha256": next(iter(protocol_hashes)) if len(protocol_hashes) == 1 else None,
        "sources": source_summaries,
        "cross_regime_base_problem_ids": cross_regime_base_ids,
        "regimes": regimes,
        "base_problems": base_problems,
    }
    payload["dataset_sha256"] = canonical_sha256(payload)
    return payload


def build_unified_benchmark_catalog(
    *, source_plan_paths: list[tuple[str, Path]]
) -> dict[str, Any]:
    """Compatibility name for callers; the output is the single dataset."""

    return build_unified_benchmark_dataset(source_plan_paths=source_plan_paths)


def build_filtered_benchmark_view(
    *,
    source_dataset: dict[str, Any],
    exclusion_records: list[dict[str, Any]],
    benchmark_id: str,
    selection_provenance: dict[str, Any],
) -> dict[str, Any]:
    """Create a hash-bound descriptor subset while preserving source provenance.

    The source dataset remains immutable. Every exclusion must be explicit and
    the resulting view carries its selection provenance so a post-hoc view
    cannot be mistaken for the original confirmatory population.
    """

    expected_source_hash = source_dataset.get("dataset_sha256")
    unsigned_source = {
        key: value for key, value in source_dataset.items() if key != "dataset_sha256"
    }
    if (
        source_dataset.get("status") != "pass"
        or expected_source_hash != canonical_sha256(unsigned_source)
    ):
        raise ValueError("source benchmark dataset is not valid and hash-bound")
    exclusion_ids = [str(row.get("canonical_id") or "") for row in exclusion_records]
    if any(not value for value in exclusion_ids):
        raise ValueError("every exclusion record requires canonical_id")
    if len(exclusion_ids) != len(set(exclusion_ids)):
        raise ValueError("benchmark exclusions must be unique")

    source_rows = [
        row
        for regime in ("S", "M", "Q")
        for row in source_dataset["regimes"][regime]["canonical_descriptors"]
    ]
    source_ids = {str(row["canonical_id"]) for row in source_rows}
    unknown = sorted(set(exclusion_ids) - source_ids)
    if unknown:
        raise ValueError(f"benchmark exclusions are absent from source dataset: {unknown}")
    excluded = set(exclusion_ids)
    rows = [copy.deepcopy(row) for row in source_rows if row["canonical_id"] not in excluded]
    base_problems = _hierarchical_base_problems(rows)
    base_by_id = {row["base_problem_id"]: row for row in base_problems}
    regimes = _regime_payloads(rows)
    sources = _filtered_source_summaries(rows, source_dataset["sources"])
    source_alias_keys = [
        alias["source_alias_id"] for row in rows for alias in row["source_aliases"]
    ]
    cross_regime_base_ids = sorted(
        base_id for base_id, row in base_by_id.items() if len(row["regimes"]) > 1
    )
    blockers = _integrity_blockers(
        rows=rows,
        source_summaries=sources,
        source_alias_keys=source_alias_keys,
        protocol_hashes={str(source_dataset.get("protocol_sha256"))},
    )
    payload: dict[str, Any] = {
        "schema_version": "atsolver-unified-smq-benchmark-v1",
        "benchmark_id": benchmark_id,
        "status": "pass" if not blockers else "fail",
        "blockers": blockers,
        "summary": _benchmark_summary(
            rows=rows,
            regimes=regimes,
            base_problems=base_problems,
            cross_regime_base_ids=cross_regime_base_ids,
            source_alias_keys=source_alias_keys,
        ),
        "protocol_sha256": source_dataset.get("protocol_sha256"),
        "sources": sources,
        "cross_regime_base_problem_ids": cross_regime_base_ids,
        "regimes": regimes,
        "base_problems": base_problems,
        "parent_dataset_sha256": expected_source_hash,
        "selection_provenance": {
            **copy.deepcopy(selection_provenance),
            "excluded_descriptor_count": len(exclusion_records),
            "exclusions": copy.deepcopy(exclusion_records),
        },
    }
    payload["dataset_sha256"] = canonical_sha256(payload)
    return payload


def _regime_payloads(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    regimes: dict[str, dict[str, Any]] = {}
    for regime in ("S", "M", "Q"):
        descriptors = [row for row in rows if row["regime"] == regime]
        task_ids = sorted({str(row["numerical_task_id"]) for row in descriptors})
        base_ids = sorted({str(row["base_problem_id"]) for row in descriptors})
        regimes[regime] = {
            "source_label_count": sum(len(row["source_aliases"]) for row in descriptors),
            "canonical_descriptor_count": len(descriptors),
            "canonical_numerical_task_count": len(task_ids),
            "canonical_base_problem_count": len(base_ids),
            "base_problem_ids": base_ids,
            "numerical_task_ids": task_ids,
            "canonical_descriptors": descriptors,
        }
    return regimes


def _filtered_source_summaries(
    rows: list[dict[str, Any]], source_summaries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    aliases_by_source: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for row in rows:
        for alias in row["source_aliases"]:
            aliases_by_source[str(alias["source_collection"])].append(
                (str(row["canonical_id"]), alias)
            )
    output = []
    for original in source_summaries:
        source_id = str(original["source_collection"])
        aliases = aliases_by_source.get(source_id, [])
        descriptor_ids = {descriptor_id for descriptor_id, _ in aliases}
        regime_counts = Counter()
        workload_ids = []
        regime_by_id = {str(row["canonical_id"]): str(row["regime"]) for row in rows}
        for descriptor_id, alias in aliases:
            regime_counts[regime_by_id[descriptor_id]] += 1
            workload_ids.append(str(alias["source_workload_id"]))
        output.append(
            {
                **copy.deepcopy(original),
                "source_label_count": len(aliases),
                "canonical_descriptor_count_within_source": len(descriptor_ids),
                "collapsed_alias_count_within_source": len(aliases) - len(descriptor_ids),
                "regime_source_label_counts": dict(sorted(regime_counts.items())),
                "duplicate_source_workload_ids": _duplicates(workload_ids),
            }
        )
    return output


def _benchmark_summary(
    *,
    rows: list[dict[str, Any]],
    regimes: dict[str, dict[str, Any]],
    base_problems: list[dict[str, Any]],
    cross_regime_base_ids: list[str],
    source_alias_keys: list[str],
) -> dict[str, Any]:
    return {
        "source_label_count": len(source_alias_keys),
        "canonical_descriptor_count": len(rows),
        "source_alias_labels_collapsed": len(source_alias_keys) - len(rows),
        "canonical_numerical_task_count": sum(
            len(row["numerical_tasks"]) for row in base_problems
        ),
        "canonical_base_problem_count": len(base_problems),
        "cross_regime_base_problem_count": len(cross_regime_base_ids),
        "regime_source_label_counts": {
            regime: int(regimes[regime]["source_label_count"])
            for regime in ("S", "M", "Q")
        },
        "regime_canonical_descriptor_counts": {
            regime: int(regimes[regime]["canonical_descriptor_count"])
            for regime in ("S", "M", "Q")
        },
        "regime_canonical_numerical_task_counts": {
            regime: int(regimes[regime]["canonical_numerical_task_count"])
            for regime in ("S", "M", "Q")
        },
        "regime_canonical_base_problem_counts": {
            regime: int(regimes[regime]["canonical_base_problem_count"])
            for regime in ("S", "M", "Q")
        },
        "sampling_unit_for_generalization": "base_problem_id",
        "execution_unit": "numerical_task_id",
        "matched_contract_unit": "canonical_descriptor_id",
        "classification_rule": "Every executable descriptor belongs to exactly one of S, M, or Q.",
        "deduplication_rule": (
            "Identical complete numerical-input and contract descriptors execute once; "
            "all retained original labels remain source aliases on that record."
        ),
    }


def _integrity_blockers(
    *,
    rows: list[dict[str, Any]],
    source_summaries: list[dict[str, Any]],
    source_alias_keys: list[str],
    protocol_hashes: set[str],
) -> list[str]:
    blockers: list[str] = []
    if len(protocol_hashes) != 1:
        blockers.append("source_protocol_hash_mismatch")
    if len(source_alias_keys) != len(set(source_alias_keys)):
        blockers.append("duplicate_source_alias_id")
    if any(summary["duplicate_source_workload_ids"] for summary in source_summaries):
        blockers.append("duplicate_source_workload_id")
    canonical_ids = [str(row["canonical_id"]) for row in rows]
    if len(canonical_ids) != len(set(canonical_ids)):
        blockers.append("duplicate_canonical_descriptor_id")
    if any(not row["descriptor_payload"].get("contract") for row in rows):
        blockers.append("canonical_descriptor_without_contract")
    if any(not row["source_aliases"] for row in rows):
        blockers.append("canonical_descriptor_without_source_alias")
    observed_regimes = {str(row["regime"]) for row in rows}
    if observed_regimes != {"S", "M", "Q"}:
        blockers.append("dataset_must_contain_exactly_s_m_q")
    reconstructed_aliases = [
        alias["source_alias_id"] for row in rows for alias in row["source_aliases"]
    ]
    if sorted(reconstructed_aliases) != sorted(source_alias_keys):
        blockers.append("source_alias_coverage_mismatch")
    return blockers


def _formal_descriptor_payload(workload: dict[str, Any]) -> dict[str, Any]:
    """Identity of the complete executable problem, excluding source labels."""

    contract = dict(workload["contract"])
    contract.pop("contract_id", None)
    capability = dict(contract.get("capability_record", {}))
    capability.pop("environment_fingerprint_sha256", None)
    contract["capability_record"] = capability
    input_payload = _numerical_input_payload(workload)
    return {
        **input_payload,
        "case_specs": [
            {"generator": spec["generator"], "params": spec.get("params", {})}
            for spec in workload["case_specs"]
        ],
        "contract": contract,
        "prespecified_missing_result_reasons": list(
            workload.get("prespecified_missing_result_reasons", [])
        ),
        "natural_language_context": workload.get("natural_language_context"),
    }


def _numerical_input_payload(workload: dict[str, Any]) -> dict[str, Any]:
    """Identity of matrices plus RHS inputs, independent of constraints."""

    regime = str(workload["contract"]["regime"])
    return {
        "regime": regime,
        "case_specs": _numerical_case_specs(workload),
        "rhs_seeds": [] if regime == "S" else list(workload.get("rhs_seeds", [])),
        "rhs_paths": list(workload.get("rhs_paths", [])),
    }


def _matrix_sequence_payload(workload: dict[str, Any]) -> dict[str, Any]:
    """Identity of one matrix or matrix sequence, excluding RHS and contract."""

    return {"case_specs": _numerical_case_specs(workload)}


def _numerical_case_specs(workload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for spec in workload["case_specs"]:
        params = {
            key: value
            for key, value in spec.get("params", {}).items()
            if key not in {"metadata", "paper320_provenance"}
        }
        rows.append({"generator": spec["generator"], "params": params})
    return rows


def _canonical_workload_plan(
    *, item_payload: dict[str, Any], descriptor_id: str, regime: str
) -> dict[str, Any]:
    payload = copy.deepcopy(item_payload)
    payload["workload"]["workload_id"] = f"benchmark::{regime}::{descriptor_id}"
    payload["workload"]["contract"]["contract_id"] = f"benchmark-contract::{descriptor_id}"
    return FormalWorkloadPlan.model_validate(payload).model_dump(mode="json")


def _canonical_row(
    *,
    descriptor_id: str,
    descriptor_payload: dict[str, Any],
    numerical_task_id: str,
    base_problem_id: str,
    numerical_input_payload: dict[str, Any],
    matrix_sequence_payload: dict[str, Any],
    canonical_workload_plan: dict[str, Any],
    preferred_source_collection: str,
) -> dict[str, Any]:
    return {
        "canonical_id": descriptor_id,
        "regime": descriptor_payload["regime"],
        "base_problem_id": base_problem_id,
        "numerical_task_id": numerical_task_id,
        "descriptor_payload": descriptor_payload,
        "canonical_workload_plan": canonical_workload_plan,
        "preferred_source_collection": preferred_source_collection,
        "source_aliases": [],
        "numerical_input_payload": numerical_input_payload,
        "matrix_sequence_payload": matrix_sequence_payload,
    }


def _hierarchical_base_problems(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Store base/task data once and reference descriptor records by ID."""

    bases: dict[str, dict[str, Any]] = {}
    task_maps: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        base_id = str(row["base_problem_id"])
        task_id = str(row["numerical_task_id"])
        base = bases.setdefault(
            base_id,
            {
                "base_problem_id": base_id,
                "matrix_sequence_payload": row["matrix_sequence_payload"],
                "regimes": set(),
                "source_collections": set(),
            },
        )
        base["regimes"].add(str(row["regime"]))
        task = task_maps[base_id].setdefault(
            task_id,
            {
                "numerical_task_id": task_id,
                "regime": str(row["regime"]),
                "numerical_input_payload": row["numerical_input_payload"],
                "canonical_descriptor_ids": [],
            },
        )
        task["canonical_descriptor_ids"].append(str(row["canonical_id"]))
        for alias in row["source_aliases"]:
            base["source_collections"].add(str(alias["source_collection"]))

    output = []
    for base_id, base in sorted(bases.items()):
        tasks = []
        for _, task in sorted(task_maps[base_id].items()):
            task["canonical_descriptor_ids"] = sorted(task["canonical_descriptor_ids"])
            tasks.append(task)
        base["regimes"] = sorted(base["regimes"])
        base["source_collections"] = sorted(base["source_collections"])
        base["numerical_tasks"] = tasks
        base["numerical_task_count"] = len(tasks)
        base["canonical_descriptor_count"] = sum(
            len(task["canonical_descriptor_ids"]) for task in tasks
        )
        output.append(base)
    return output


def _duplicates(values: list[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)

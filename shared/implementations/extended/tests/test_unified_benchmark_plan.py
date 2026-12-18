from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from agentic_solver.formal_protocol.aggregate import _population_maps
from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.benchmark_catalog import build_unified_benchmark_dataset
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan, verify_campaign_plan
from agentic_solver.formal_protocol.contract_grid import expand_plan_over_contract_grid
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    FORMAL_POPULATION_REQUIRED_ROW_FIELDS,
    augment_population_for_plans,
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.schemas import FormalWorkloadPlan
from agentic_solver.formal_protocol.unified_benchmark_plan import (
    build_unified_benchmark_campaign_plan,
    build_unified_benchmark_execution_view,
    build_unified_benchmark_population,
)


def _source_plans(root: Path) -> list[tuple[str, Path]]:
    return [
        (
            "main113",
            root
            / "configs/formal_protocol/completion_candidate_20260814/main_plans/"
            "evaluation_campaign_plan.candidate.json",
        ),
        (
            "external64",
            root
            / "configs/formal_protocol/completion_external_stress_candidate_20260814/plan/"
            "external_stress_campaign_plan.candidate.json",
        ),
        (
            "screening12",
            root
            / "configs/formal_protocol/completion_mathematical_screening_20260814/"
            "formal_screening_plan.candidate.json",
        ),
        (
            "paper320",
            root
            / "configs/formal_protocol/completion_paper320_compatibility_20260815/"
            "paper320_compatibility_campaign_plan.candidate.json",
        ),
        (
            "legacy167",
            root
            / "configs/formal_protocol/completion_candidate_20260814/legacy_regression/"
            "v6_legacy_v2_unique_167_live.candidate.json",
        ),
    ]


def _release_dataset(root: Path) -> dict:
    return json.loads(
        (
            root / "configs/formal_protocol/completion_benchmark_dataset_20260815.json"
        ).read_text(encoding="utf-8")
    )


def _release_template(root: Path, dataset: dict):
    template = load_campaign_plan(
        root
        / "configs/formal_protocol/final_native_study/"
        "unified_benchmark_450_140_30.template.candidate.json",
        require_frozen=False,
    )
    # Contract-sensitivity source IDs are part of the frozen source catalog.
    # The current native template intentionally contains only the curated
    # execution view, so reattach that source metadata when testing the legacy
    # 628-contract builder.
    main_metadata = next(
        row["declared_source_metadata"]
        for row in dataset["sources"]
        if row["source_collection"] == "main113"
    )
    return template.model_copy(
        update={
            "evaluation_panel": {
                **template.evaluation_panel,
                "contract_sensitivity_workload_ids": main_metadata[
                    "contract_sensitivity_workload_ids"
                ],
            }
        }
    )


def _reviewable_calibration() -> dict:
    payload = {
        "status": "ready_for_review",
        "target_tolerances": [1e-8, 1e-6],
        "recommended_resource_conditions": [
            {
                "condition_id": "relaxed",
                "peak_memory_bytes": 1_073_741_824,
                "per_action_timeout_sec": 30.0,
            },
            {
                "condition_id": "ram_constrained",
                "peak_memory_bytes": 268_435_456,
                "per_action_timeout_sec": 30.0,
            },
            {
                "condition_id": "time_constrained",
                "peak_memory_bytes": 1_073_741_824,
                "per_action_timeout_sec": 5.0,
            },
        ],
        "incumbent_replacement_margin": {
            "status": "candidate",
            "absolute_improvement_sec": 0.0,
            "relative_improvement_fraction": 0.0,
        },
        "search_overhead_estimates_sec": {
            "provider_latency_p10": 0.1,
            "action_worker_startup_p10": 0.1,
        },
        "memory_contract_scope": "process_peak_rss",
        "time_contract_scope": "fresh_action_worker_wall",
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload


def test_unified_dataset_drives_one_deduplicated_executable_plan() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = _release_dataset(root)
    template = _release_template(root, dataset)
    plan = build_unified_benchmark_campaign_plan(
        dataset=dataset,
        template_plan=template,
        dataset_path="configs/formal_protocol/completion_benchmark_dataset_20260815.json",
    )
    assert verify_campaign_plan(plan)
    assert len(plan.workloads) == 628
    assert len({item.workload.workload_id for item in plan.workloads}) == 628
    assert Counter(item.workload.contract.regime for item in plan.workloads) == {
        "S": 454,
        "M": 140,
        "Q": 34,
    }
    assert plan.evaluation_panel["source_collections_are_provenance_aliases_only"] is True
    assert plan.evaluation_panel["benchmark_dataset_sha256"] == dataset["dataset_sha256"]
    assert len(plan.evaluation_panel["canonical_contract_workload_ids"]) == 113
    assert len(plan.evaluation_panel["contract_sensitivity_workload_ids"]) == 12
    assert all(
        item.workload.contract.incumbent_min_absolute_improvement_sec == 0.0
        and item.workload.contract.incumbent_min_relative_improvement == 0.0
        for item in plan.workloads
    )


def test_unified_population_covers_all_source_provenance() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = build_unified_benchmark_dataset(source_plan_paths=_source_plans(root))
    population = build_unified_benchmark_population(dataset, repo_root=root)
    assert population["status"] == "pass"
    assert population["freeze_blockers"] == []
    assert population["split_counts"] == {"formal_evaluation": population["case_count"]}
    assert population["schema_version"] == "atsolver-unified-smq-population-v2"
    assert population["split_group_count"] > 0
    assert not formal_population_violations(
        population,
        allowed_statuses={"pass"},
    )
    assert all(
        all(row.get(field) is not None for field in FORMAL_POPULATION_REQUIRED_ROW_FIELDS)
        for row in population["rows"]
    )
    known = {row["benchmark_spec_sha256"] for row in population["rows"]}
    used = {
        provenance
        for regime in ("S", "M", "Q")
        for descriptor in dataset["regimes"][regime]["canonical_descriptors"]
        for provenance in descriptor["canonical_workload_plan"]["workload"].get(
            "provenance_sha256s", []
        )
    }
    assert used <= known


def test_population_augmentation_adds_only_disjoint_pilot_rows() -> None:
    root = Path(__file__).resolve().parents[1]
    base = json.loads(
        (
            root
            / "configs/formal_protocol/final_native_study/"
            "confirmatory_outcome_blind_454_140_34/population_manifest.candidate.json"
        ).read_text(encoding="utf-8")
    )
    source = json.loads(
        (root / "configs/formal_protocol/population_manifest.suitesparse_v3_candidate.json")
        .read_text(encoding="utf-8")
    )
    plan = load_campaign_plan(
        root
        / "configs/formal_protocol/final_native_study/"
        "four_workload_numeric_smoke.candidate.json",
        require_frozen=False,
    )

    augmented = augment_population_for_plans(
        base_population=base,
        source_population=source,
        plans=[plan],
        repo_root=root,
    )

    assert augmented["split_counts"]["development"] == 6
    assert augmented["split_leakage"] == []
    assert not formal_population_violations(
        augmented,
        allowed_statuses={"pass"},
    )


def test_unified_population_schema_rejects_alias_only_rows() -> None:
    payload = {
        "schema_version": "atsolver-unified-smq-population-v1",
        "status": "pass",
        "case_count": 1,
        "split_counts": {"formal_evaluation": 1},
        "freeze_blockers": [],
        "rows": [
            {
                "benchmark_spec": {
                    "case_id": "case",
                    "generator": "poisson_2d",
                    "params": {"n": 8},
                },
                "benchmark_spec_sha256": "0" * 64,
                "generator": "poisson_2d",
                "split": "formal_evaluation",
            }
        ],
    }

    violations = formal_population_violations(payload, allowed_statuses={"pass"})

    assert "population_row_0:split_group_missing" in violations
    assert "population_row_0:matrix_sha256_missing" in violations
    assert "population_row_0:rhs_sha256_missing" in violations
    assert "population_row_0:benchmark_spec_hash_mismatch" in violations


def test_unified_population_is_directly_consumable_by_aggregation(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = build_unified_benchmark_dataset(source_plan_paths=_source_plans(root))
    population = build_unified_benchmark_population(dataset, repo_root=root)
    path = tmp_path / "population.json"
    path.write_text(json.dumps(population), encoding="utf-8")

    blocks, matrices, splits, loaded = _population_maps(
        path,
        require_frozen=False,
    )

    assert loaded["candidate_sha256"] == population["candidate_sha256"]
    assert len(blocks) == population["case_count"]
    assert len(matrices) == population["case_count"]
    assert set(splits.values()) == {"formal_evaluation"}


def test_population_identity_changes_from_candidate_to_frozen_artifact() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = build_unified_benchmark_dataset(source_plan_paths=_source_plans(root))
    candidate = build_unified_benchmark_population(dataset, repo_root=root)
    candidate_identity = formal_population_identity_sha256(candidate)
    unsigned = {
        key: value for key, value in candidate.items() if key != "candidate_sha256"
    }
    unsigned["status"] = "frozen"
    unsigned["source_candidate_sha256"] = candidate_identity
    unsigned["governance"] = {"approval_record": "test approval"}
    frozen = seal_artifact(unsigned)

    assert formal_population_identity_sha256(frozen) == frozen["artifact_sha256"]
    assert frozen["artifact_sha256"] != candidate_identity


def test_population_identity_rejects_tampering() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = build_unified_benchmark_dataset(source_plan_paths=_source_plans(root))
    candidate = build_unified_benchmark_population(dataset, repo_root=root)
    candidate["case_count"] += 1

    try:
        formal_population_identity_sha256(candidate)
    except ValueError as exc:
        assert "candidate_sha256 mismatch" in str(exc)
    else:
        raise AssertionError("tampered population identity was accepted")


def test_execution_view_rebinds_code_without_changing_m_descriptors() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = _release_dataset(root)
    template = _release_template(root, dataset)
    execution_sha = "f" * 64
    plan = build_unified_benchmark_execution_view(
        dataset=dataset,
        template_plan=template,
        dataset_path="configs/formal_protocol/completion_benchmark_dataset_20260815.json",
        regimes=("M",),
        protocol_sha256=execution_sha,
        plan_id="test-m-only-execution-view",
        purpose="development_pilot",
        analysis_revision="test-m-only-view",
    )

    expected = [
        FormalWorkloadPlan.model_validate(row["canonical_workload_plan"]).model_dump(
            mode="json"
        )
        for row in dataset["regimes"]["M"]["canonical_descriptors"]
    ]
    assert verify_campaign_plan(plan)
    assert plan.protocol_sha256 == execution_sha
    assert plan.evaluation_panel["benchmark_dataset_sha256"] == dataset["dataset_sha256"]
    assert (
        plan.evaluation_panel["benchmark_dataset_construction_protocol_sha256"]
        == dataset["protocol_sha256"]
    )
    assert plan.evaluation_panel["classification"] == ["M"]
    assert plan.evaluation_panel["canonical_descriptor_count"] == 140
    assert [item.model_dump(mode="json") for item in plan.workloads] == expected


def test_unified_contract_expansion_preserves_non_main_source_contracts() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = _release_dataset(root)
    template = _release_template(root, dataset)
    plan = build_unified_benchmark_campaign_plan(
        dataset=dataset,
        template_plan=template,
        dataset_path="configs/formal_protocol/completion_benchmark_dataset_20260815.json",
    )
    calibration = _reviewable_calibration()
    main_ids = set(plan.evaluation_panel["canonical_contract_workload_ids"])
    preserved = next(
        item for item in plan.workloads if item.workload.workload_id not in main_ids
    )
    original_contract = preserved.workload.contract.model_dump(mode="json")
    expanded = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    assert len(expanded.workloads) == 688
    expanded_preserved = next(
        item
        for item in expanded.workloads
        if item.workload.workload_id == preserved.workload.workload_id
    )
    assert expanded_preserved.workload.contract.model_dump(mode="json") == original_contract
    assert all(
        item.workload.contract.incumbent_min_absolute_improvement_sec == 0.0
        and item.workload.contract.incumbent_min_relative_improvement == 0.0
        for item in expanded.workloads
    )

from __future__ import annotations

from pathlib import Path

from agentic_solver.cli.audit_unified_benchmark_dataset import build_audit


def test_authoritative_unified_benchmark_is_valid_and_outcome_blind() -> None:
    root = Path(__file__).resolve().parents[1]
    audit = build_audit(
        root / "configs/formal_protocol/completion_benchmark_dataset_20260815.json",
        project_root=root,
        suitesparse_stats_path=root / "data/metadata/suitesparse_ssstats_20231031.csv",
    )

    assert audit["status"] == "pass"
    assert audit["integrity"]["outcome_fields_consumed"] == []
    assert audit["integrity"]["objective_exclusion_candidates"] == []
    assert audit["regimes"]["S"]["canonical_descriptor_count"] == 454
    assert audit["regimes"]["M"]["canonical_descriptor_count"] == 140
    assert audit["regimes"]["Q"]["canonical_descriptor_count"] == 34
    assert audit["s_450_request"]["decision"] == "preserve_454"


def test_authoritative_unified_benchmark_covers_required_lifecycles() -> None:
    root = Path(__file__).resolve().parents[1]
    audit = build_audit(
        root / "configs/formal_protocol/completion_benchmark_dataset_20260815.json",
        project_root=root,
        suitesparse_stats_path=root / "data/metadata/suitesparse_ssstats_20231031.csv",
    )

    assert audit["regimes"]["S"]["rhs_count_distribution"] == {"1": 454}
    assert audit["regimes"]["M"]["rhs_count_distribution"] == {
        "2": 20,
        "4": 30,
        "8": 40,
        "16": 30,
        "32": 20,
    }
    assert audit["regimes"]["Q"]["system_count_distribution"] == {"6": 34}


def test_curated_450_140_30_view_is_structurally_valid_but_selection_limited() -> None:
    root = Path(__file__).resolve().parents[1]
    audit = build_audit(
        root / "configs/formal_protocol/final_benchmark_dataset_450_140_30.json",
        project_root=root,
        suitesparse_stats_path=root / "data/metadata/suitesparse_ssstats_20231031.csv",
    )

    assert audit["status"] == "pass"
    assert audit["regimes"]["S"]["canonical_descriptor_count"] == 450
    assert audit["regimes"]["M"]["canonical_descriptor_count"] == 140
    assert audit["regimes"]["Q"]["canonical_descriptor_count"] == 30
    assert audit["s_450_request"]["decision"] == "posthoc_curated_450_view"
    assert audit["selection_audit"]["selection_outcome_informed"] is True
    assert audit["selection_audit"]["confirmatory_eligible_as_original_population"] is False

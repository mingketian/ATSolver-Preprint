from __future__ import annotations

from agentic_solver.matrix_cases.registry import load_matrix_registry
from agentic_solver.matrix_cases.suitesparse_subset import (
    build_suitesparse_download_plan,
    load_suitesparse_subset_manifest,
    validate_suitesparse_subset_manifest,
)


def test_suitesparse_subset_manifest_is_valid() -> None:
    registry = load_matrix_registry()
    manifest = load_suitesparse_subset_manifest()
    assert manifest.subset_id == "stage9_suitesparse_small_candidate_subset_v0"
    assert validate_suitesparse_subset_manifest(manifest, registry) == []
    assert len(manifest.candidate_entries) >= 5


def test_suitesparse_subset_download_plan_is_offline_and_opt_in() -> None:
    registry = load_matrix_registry()
    manifest = load_suitesparse_subset_manifest()
    plans, summary = build_suitesparse_download_plan(manifest, registry)
    assert len(plans) == len(manifest.candidate_entries)
    assert summary.registry_missing_count == 0
    assert summary.download_required_count + summary.ready_count == len(plans)
    assert summary.ready_count >= 1
    assert all(
        plan.action == (
            "ready_for_required_benchmark"
            if plan.cached and plan.checksum_ok and plan.has_fixed_sha256
            else "download_opt_in_required"
        )
        for plan in plans
    )
    assert all(plan.download_url for plan in plans)
    assert all(plan.source_url and plan.source_url.startswith("https://sparse.tamu.edu/") for plan in plans)


def test_suitesparse_subset_has_multiple_structure_labels() -> None:
    manifest = load_suitesparse_subset_manifest()
    labels = {candidate.structure_label for candidate in manifest.candidate_entries}
    assert {"spd_structural", "symmetric_indefinite", "unsymmetric_process"}.issubset(labels)

from __future__ import annotations

import json

import pytest

from agentic_solver.matrix_cases.suitesparse_selection import (
    DEFAULT_DOMAIN_STRATA,
    EXTERNAL_STRESS_TARGETS,
    build_external_stress_candidate_manifest,
    build_submission_candidate_manifest,
    build_submission_registry_candidate,
    load_statistics_snapshot,
    select_submission_candidates,
    select_external_stress_candidates,
    write_submission_candidate_manifest,
)


def test_official_snapshot_is_complete_and_selection_is_deterministic() -> None:
    rows, metadata = load_statistics_snapshot()
    first = select_submission_candidates(rows)
    second = select_submission_candidates(list(reversed(rows)))

    assert metadata["declared_count"] == 2904
    assert metadata["observed_count"] == 2904
    assert [candidate.matrix_id for candidate in first] == [candidate.matrix_id for candidate in second]
    assert len(first) == 40
    assert {candidate.stratum for candidate in first} == set(DEFAULT_DOMAIN_STRATA)
    assert sum(candidate.size_tier == "medium" for candidate in first) == 31
    assert sum(candidate.size_tier == "large" for candidate in first) == 9
    assert all(candidate.rhs_protocol == "synthetic_ones" for candidate in first)
    assert all(
        1000 <= candidate.n_rows <= 10000 and candidate.numerical_nnz <= 200000
        for candidate in first
        if candidate.size_tier == "medium"
    )
    assert all(
        10001 <= candidate.n_rows <= 100000 and candidate.numerical_nnz <= 2000000
        for candidate in first
        if candidate.size_tier == "large"
    )


def test_candidate_manifest_is_not_frozen_and_records_selection_provenance(tmp_path) -> None:
    manifest = build_submission_candidate_manifest()
    path = write_submission_candidate_manifest(manifest, tmp_path / "candidate.json")
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["status"] == "candidate_not_frozen"
    assert len(payload["snapshot_sha256"]) == 64
    assert payload["snapshot_declared_matrix_count"] == 2904
    assert payload["selection_stage"].startswith("selection uses only official metadata")
    assert "freeze the manifest" in payload["acceptance_gates"][-1]


def test_selection_fails_closed_when_a_preregistered_stratum_has_no_candidate() -> None:
    rows, _ = load_statistics_snapshot()
    with pytest.raises(ValueError, match="no eligible SuiteSparse matrix"):
        select_submission_candidates(rows, domain_strata=("not a real SuiteSparse kind",))


def test_registry_candidate_keeps_selection_nonformal_until_cache_freeze() -> None:
    manifest = build_submission_candidate_manifest()
    registry = build_submission_registry_candidate(manifest)
    selected = [entry for entry in registry.entries if entry.selection_manifest_id == manifest.manifest_id]

    assert len(selected) == len(manifest.candidates)
    assert all(entry.download_required for entry in selected)
    assert all(not entry.formal_submission_required for entry in selected)
    assert all(entry.sha256 is None for entry in selected)
    assert all(entry.rhs_protocol == "synthetic_ones" for entry in selected)


def test_external_stress_selection_is_outcome_blind_disjoint_and_balanced() -> None:
    rows, _ = load_statistics_snapshot()
    main = build_submission_candidate_manifest()
    excluded = {(item.group, item.name) for item in main.candidates}
    first = select_external_stress_candidates(rows, excluded_matrix_keys=excluded)
    second = select_external_stress_candidates(list(reversed(rows)), excluded_matrix_keys=excluded)

    assert [item.matrix_id for item in first] == [item.matrix_id for item in second]
    assert len(first) == len(EXTERNAL_STRESS_TARGETS) == 12
    assert not excluded & {(item.group, item.name) for item in first}
    assert len({item.stratum for item in first}) == 9
    structures = {item.structure_label for item in first}
    assert structures == {
        "symmetric_positive_definite",
        "symmetric_not_certified_positive_definite",
        "nonsymmetric_or_numerically_asymmetric",
    }


def test_external_stress_manifest_is_appendix_only_and_not_frozen() -> None:
    manifest = build_external_stress_candidate_manifest(
        excluded_manifest=build_submission_candidate_manifest()
    )

    assert manifest.status == "candidate_not_frozen"
    assert manifest.manifest_id == "suitesparse_external_lifecycle_stress_v1"
    assert len(manifest.candidates) == 12
    assert "separate from the frozen main-paper campaign" in manifest.acceptance_gates[0]

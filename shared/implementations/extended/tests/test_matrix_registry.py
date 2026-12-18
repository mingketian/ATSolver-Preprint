from __future__ import annotations

import pytest

from agentic_solver.benchmark.cases import list_formal_external_holdout_suite, list_suite, materialize_case
from agentic_solver.matrix_cases.registry import (
    cache_status,
    download_registry_entry,
    iter_cached_matrix_market_entries,
    load_matrix_registry,
    validate_cached_matrix_metadata,
)


def test_matrix_registry_loads_and_validates_local_fixtures() -> None:
    registry = load_matrix_registry()
    assert registry.registry_id == "agentic_solver_matrix_registry_v0"
    assert len(registry.entries) >= 4

    local_entries = [entry for entry in registry.entries if not entry.download_required]
    assert len(local_entries) == 3
    for entry in local_entries:
        status = cache_status(entry)
        assert status.exists
        assert status.checksum_ok
        assert status.sha256 == entry.sha256


def test_cached_registry_entries_can_become_benchmark_cases() -> None:
    registry = load_matrix_registry()
    entries = iter_cached_matrix_market_entries(registry)
    assert [entry.case_id for entry in entries] == [
        "registry_spd_chain_6",
        "registry_unsymmetric_convection_6",
        "registry_zero_diagonal_6",
    ]

    specs = list_suite("registered_matrix_fixtures")
    assert [spec.case_id for spec in specs] == [entry.case_id for entry in entries]
    case = materialize_case(specs[0])
    assert case.case_id == "registry_spd_chain_6"
    assert case.A.shape == (6, 6)
    assert case.metadata.source == "local_fixture"


def test_downloader_is_dry_run_without_explicit_network_permission(tmp_path) -> None:
    registry = load_matrix_registry()
    source = next(item for item in registry.entries if item.download_required)
    entry = source.model_copy(
        update={
            "matrix_path": "not_cached/test_matrix.mtx",
            "sha256": None,
        }
    )
    result = download_registry_entry(entry, root=tmp_path, allow_network=False)
    assert result.status == "dry_run"
    assert "allow-network" in (result.error_message or "")


def test_formal_external_entries_are_explicit_and_cached() -> None:
    registry = load_matrix_registry()
    required = [entry for entry in registry.entries if entry.formal_submission_required]
    assert len(required) == 3
    assert all(entry.rhs_protocol == "synthetic_ones" for entry in required)
    assert all(cache_status(entry).exists and cache_status(entry).checksum_ok for entry in required)
    assert len(list_formal_external_holdout_suite()) == len(required)


def test_formal_external_holdout_fails_closed_when_required_cache_is_missing(monkeypatch, tmp_path) -> None:
    registry = load_matrix_registry()
    required = next(entry for entry in registry.entries if entry.formal_submission_required)
    broken = registry.model_copy(
        update={
            "entries": [
                required.model_copy(update={"matrix_path": "missing/formal.mtx"}),
            ]
        }
    )
    monkeypatch.setattr("agentic_solver.benchmark.cases.load_matrix_registry", lambda path=None: broken)
    monkeypatch.setattr(
        "agentic_solver.benchmark.cases.cache_status",
        lambda entry: cache_status(entry, root=tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="formal external holdout cache is invalid"):
        list_formal_external_holdout_suite()


def test_cached_matrix_metadata_validation_rejects_wrong_expected_shape() -> None:
    registry = load_matrix_registry()
    entry = next(entry for entry in registry.entries if entry.formal_submission_required)
    invalid = entry.model_copy(update={"expected_n_rows": int(entry.expected_n_rows or 0) + 1})
    validation = validate_cached_matrix_metadata(invalid)

    assert not validation.valid
    assert any("n_rows mismatch" in issue for issue in validation.issues)

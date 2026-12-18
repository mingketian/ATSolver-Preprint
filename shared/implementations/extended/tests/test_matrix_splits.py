from __future__ import annotations

import pytest

from agentic_solver.benchmark.cases import list_suite, materialize_case
from agentic_solver.matrix_cases.registry import load_matrix_registry
from agentic_solver.matrix_cases.splits import (
    SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES,
    entries_for_registry_split,
    load_matrix_split_manifest,
    summarize_registry_splits,
    validate_matrix_split_manifest,
)


def test_registry_split_manifest_is_valid_and_disjoint() -> None:
    registry = load_matrix_registry()
    manifest = load_matrix_split_manifest()
    assert validate_matrix_split_manifest(manifest, registry) == []

    seen: set[str] = set()
    for split_name in SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES:
        matrix_ids = manifest.splits[split_name]
        assert matrix_ids
        assert seen.isdisjoint(matrix_ids)
        seen.update(matrix_ids)


def test_registry_split_suites_are_listable_and_materializable() -> None:
    for split_name in SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES:
        specs = list_suite(split_name)
        entries = entries_for_registry_split(split_name)
        assert [spec.case_id for spec in specs] == [entry.case_id for entry in entries]
        case = materialize_case(specs[0])
        assert case.case_id == entries[0].case_id
        assert case.A.shape[0] == case.A.shape[1]


def test_registry_split_summary_reports_cached_required_entries() -> None:
    summaries = summarize_registry_splits()
    assert {summary.split_name for summary in summaries} == set(SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES)
    for summary in summaries:
        assert summary.matrix_count == 1
        assert summary.cached_count == 1
        assert summary.missing_count == 0
        assert summary.checksum_failed_count == 0
        assert summary.download_required_count == 0


def test_unknown_registry_split_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unknown registry split"):
        entries_for_registry_split("registry_dev")

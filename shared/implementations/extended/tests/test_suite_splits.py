from __future__ import annotations

import pytest

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, SUPPORTED_SUITE_NAMES, list_suite


def test_supported_suite_names_are_listable() -> None:
    for suite_name in SUPPORTED_SUITE_NAMES:
        assert list_suite(suite_name)


def test_research_splits_use_distinct_case_ids() -> None:
    split_names = ["train", "validation", "test", "hard"]
    split_ids = {name: {case.case_id for case in list_suite(name)} for name in split_names}
    for name, case_ids in split_ids.items():
        assert len(case_ids) == len(list_suite(name))
        assert all(case_id.startswith(f"{name}_") for case_id in case_ids)

    seen: set[str] = set()
    for case_ids in split_ids.values():
        assert seen.isdisjoint(case_ids)
        seen.update(case_ids)


def test_unknown_suite_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unknown benchmark suite"):
        list_suite("dev")


def test_case_spec_params_are_not_shared() -> None:
    left = BenchmarkCaseSpec(case_id="left", generator="bad")
    right = BenchmarkCaseSpec(case_id="right", generator="bad")
    left.params["mutated"] = True
    assert "mutated" not in right.params

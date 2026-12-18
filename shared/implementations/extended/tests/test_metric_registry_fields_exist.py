"""The shipped metric registry must not promise columns the data lacks.

``formal_metric_registry.json`` travels with every aggregate as the authoritative
semantics for each estimand, and Appendix N requires every reported display to
name its fields. Two entries declared fields the aggregate never wrote, so a
reviewer reading the registry against the CSV would have found them missing.
The check now runs at write time for the whole registry, because the same drift
reappears the next time a metric is added.
"""

from __future__ import annotations

import pytest

from agentic_solver.formal_protocol.aggregate import (
    REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS,
    assert_registry_fields_emitted,
    registry_declared_fields,
)


def _row_with_every_declared_field() -> dict[str, object]:
    return {
        field: 0
        for field in registry_declared_fields()
        if field not in REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS
    }


def test_a_row_carrying_every_declared_field_passes() -> None:
    assert_registry_fields_emitted([_row_with_every_declared_field()])


def test_a_missing_declared_field_fails_closed() -> None:
    row = _row_with_every_declared_field()
    row.pop("setup_time_sec")

    with pytest.raises(ValueError, match="setup_time_sec"):
        assert_registry_fields_emitted([row])


def test_the_two_previously_missing_fields_are_declared_and_required() -> None:
    """Pin the specific regression: both were declared but never written."""

    declared = registry_declared_fields()

    for field in ("rejected_execution_count", "failure_label_counts"):
        assert field in declared
        assert field not in REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS
        row = _row_with_every_declared_field()
        row.pop(field)
        with pytest.raises(ValueError, match=field):
            assert_registry_fields_emitted([row])


def test_companion_exemptions_name_real_registry_fields() -> None:
    """An exemption must name a declared field, not paper over a typo."""

    declared = registry_declared_fields()

    for field in REGISTRY_FIELDS_IN_COMPANION_ARTIFACTS:
        assert field in declared, f"stale exemption for an undeclared field: {field}"


def test_no_rows_is_not_an_error() -> None:
    """A campaign that produced nothing must not fail this check."""

    assert_registry_fields_emitted([])

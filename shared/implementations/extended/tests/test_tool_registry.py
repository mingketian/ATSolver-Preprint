import pytest

from agentic_solver.tools.registry import ToolNotFoundError, build_stage0_registry


def test_stage0_registry_lists_expected_tools():
    registry = build_stage0_registry()
    names = {spec.name for spec in registry.specs()}
    assert {
        "profile_matrix",
        "list_workflows",
        "execute_workflow",
        "validate_trace",
        "classify_failure",
        "write_report",
    }.issubset(names)


def test_dispatch_registered_tool_records_trace():
    registry = build_stage0_registry()
    output = registry.dispatch("profile_matrix", {"case_id": "poisson_2d_small"})
    assert output["case_id"] == "poisson_2d_small"
    assert len(registry.trace_store.records) == 1
    record = registry.trace_store.records[0]
    assert record.tool_name == "profile_matrix"
    assert record.status == "success"
    assert record.duration_sec is not None


def test_unknown_tool_is_rejected():
    registry = build_stage0_registry()
    with pytest.raises(ToolNotFoundError):
        registry.dispatch("not_a_tool", {})

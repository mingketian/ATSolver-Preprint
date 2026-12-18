import pytest

from agentic_solver.tools.permissions import PermissionContext, PermissionDeniedError
from agentic_solver.tools.registry import build_stage0_registry


def test_permission_denial_is_structured_trace():
    registry = build_stage0_registry()
    context = PermissionContext(allowed_permissions={"read"})
    with pytest.raises(PermissionDeniedError):
        registry.dispatch("execute_workflow", {"case_id": "x"}, permission_context=context)

    assert len(registry.trace_store.records) == 1
    record = registry.trace_store.records[0]
    assert record.status == "denied"
    assert "Permission denied" in (record.error or "")

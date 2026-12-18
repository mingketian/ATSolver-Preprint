import json

from agentic_solver.schemas import ToolCallRecord
from agentic_solver.tracing.redaction import redact_value
from agentic_solver.tracing.trace_store import TraceStore


def test_redaction_removes_secret_like_fields():
    value = {
        "api_key": "abc",
        "api_key_present": False,
        "nested": {"Authorization": "Bearer secret-token"},
        "normal": "keep",
    }
    redacted = redact_value(value)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["api_key_present"] is False
    assert redacted["nested"]["Authorization"] == "[REDACTED]"
    assert redacted["normal"] == "keep"


def test_trace_store_exports_jsonl_with_redaction():
    store = TraceStore()
    store.add(ToolCallRecord(tool_name="demo", arguments={"api_key": "abc"}))
    payload = store.to_jsonl()
    line = json.loads(payload)
    assert line["arguments"]["api_key"] == "[REDACTED]"

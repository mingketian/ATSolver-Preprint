from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.schemas import ToolCallRecord
from agentic_solver.tracing.redaction import redact_value


class TraceStore:
    def __init__(self) -> None:
        self.records: list[ToolCallRecord] = []

    def add(self, record: ToolCallRecord) -> None:
        self.records.append(record)

    def to_jsonl(self) -> str:
        lines = []
        for record in self.records:
            data = redact_value(record.model_dump(mode="json"))
            lines.append(json.dumps(data, sort_keys=True))
        return "\n".join(lines)

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl() + "\n", encoding="utf-8")

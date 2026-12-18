from __future__ import annotations

from typing import Any

from agentic_solver.schemas import ToolCallRecord


class HookSet:
    def before_tool(self, tool_name: str, arguments: dict[str, Any]) -> None:
        return None

    def after_tool(self, record: ToolCallRecord) -> None:
        return None

    def on_tool_error(self, record: ToolCallRecord) -> None:
        return None

from __future__ import annotations

from typing import Protocol

from agentic_solver.schemas import ToolRequest


class Provider(Protocol):
    name: str

    def plan_stage0(self, case_id: str) -> list[ToolRequest]:
        """Return a deterministic Stage 0 tool plan."""

        ...

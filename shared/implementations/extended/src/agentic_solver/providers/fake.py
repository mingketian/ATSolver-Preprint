from __future__ import annotations

from agentic_solver.schemas import ToolRequest


class FakeProvider:
    name = "fake"

    def plan_stage0(self, case_id: str) -> list[ToolRequest]:
        return [
            ToolRequest(tool_name="profile_matrix", arguments={"case_id": case_id}),
            ToolRequest(tool_name="list_workflows", arguments={"case_id": case_id}),
            ToolRequest(
                tool_name="execute_workflow",
                arguments={"case_id": case_id, "workflow_id": "cg_jacobi"},
            ),
            ToolRequest(tool_name="validate_trace", arguments={"trace_id": "fake_trace"}),
            ToolRequest(tool_name="classify_failure", arguments={"trace_id": "fake_trace"}),
            ToolRequest(tool_name="write_report", arguments={"case_id": case_id}),
        ]

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal


RetimeMode = Literal["selected_incumbent", "winner", "feasible"]


def deployment_execution_metrics(retimed, executions) -> dict[str, Any]:
    satisfied = bool(retimed.result and retimed.result.satisfied)
    component_fields = (
        "preprocess_time_sec",
        "setup_time_sec",
        "solve_time_sec",
        "verify_time_sec",
    )
    components = {field: _sum_complete(executions, field) for field in component_fields}
    deployment_time = (
        sum(float(value) for value in components.values() if value is not None)
        if satisfied and all(value is not None for value in components.values())
        else None
    )
    failure_labels = sorted({str(item.failure_label) for item in executions if item.failure_label})
    error_types = sorted(
        {str(item.action_worker_error_type) for item in executions if item.action_worker_error_type}
    )
    exitcodes = sorted(
        {int(item.action_worker_exitcode) for item in executions if item.action_worker_exitcode is not None}
    )
    return {
        "satisfied": satisfied,
        "accepted": satisfied,
        "failure_label": ";".join(failure_labels) or None,
        "true_relative_residual": _max_optional(executions, "true_relative_residual"),
        **components,
        "deployment_time_sec": deployment_time,
        "matvec_count": sum(int(item.matvec_count or 0) for item in executions),
        "preconditioner_apply_count": sum(int(item.preconditioner_apply_count or 0) for item in executions),
        "factor_nnz": _max_optional(executions, "factor_nnz"),
        "fill_ratio": _max_optional(executions, "fill_ratio"),
        "action_peak_rss_bytes": _max_optional(executions, "peak_rss_bytes"),
        "baseline_rss_bytes": _max_optional(executions, "baseline_rss_bytes"),
        "incremental_peak_rss_bytes": _max_optional(executions, "incremental_peak_rss_bytes"),
        "memory_estimate_bytes": _max_optional(executions, "memory_estimate_bytes"),
        "action_worker_wall_time_sec": _sum_complete(executions, "action_worker_wall_time_sec"),
        "action_worker_startup_time_sec": _sum_complete(executions, "action_worker_startup_time_sec"),
        "action_worker_numerical_time_sec": _sum_complete(executions, "action_worker_numerical_time_sec"),
        "action_worker_exitcode": ";".join(str(value) for value in exitcodes),
        "action_worker_error_type": ";".join(error_types),
        "action_worker_timed_out": any(item.action_worker_timed_out for item in executions),
    }


def _sum_complete(executions, field: str) -> float | None:
    if not executions:
        return None
    values = [getattr(item, field) for item in executions]
    if any(value is None for value in values):
        return None
    return sum(float(value) for value in values)


def _max_optional(executions, field: str):
    values = [getattr(item, field) for item in executions if getattr(item, field) is not None]
    return max(values, default=None)


def selected_private_proposals(result, *, mode: RetimeMode):
    accepted = [execution for execution in result.run.executions if execution.accepted]
    if not accepted:
        return []
    if mode == "selected_incumbent":
        selected_sequence = list(getattr(result, "accepted_action_sha256s", []) or [])
        if selected_sequence:
            selected = []
            cursor = 0
            for selected_hash in selected_sequence:
                execution = next(
                    (
                        item
                        for item in result.run.executions[cursor:]
                        if item.action_sha256 == selected_hash and item.accepted
                    ),
                    None,
                )
                if execution is None:
                    raise ValueError(
                        "selected deployment sequence does not resolve to an accepted execution: "
                        f"{selected_hash}"
                    )
                cursor = result.run.executions.index(execution, cursor) + 1
                proposal = next(
                    (
                        item
                        for item in result.private_proposals
                        if item.proposal_index == execution.source_proposal_index
                        and item.proposal_sha256 == selected_hash
                    ),
                    None,
                )
                if proposal is None:
                    raise ValueError(
                        f"selected deployment sequence lacks private replay material: {selected_hash}"
                    )
                selected.append(proposal)
            return selected
        selected_hash = result.accepted_action_sha256
        if not selected_hash:
            raise ValueError("satisfied run is missing its selected incumbent hash")
        selected_executions = [
            execution for execution in accepted if execution.action_sha256 == selected_hash
        ]
        if len(selected_executions) != 1:
            raise ValueError(
                f"selected incumbent does not resolve to exactly one accepted execution: {selected_hash}"
            )
        selected_proposal_index = selected_executions[0].source_proposal_index
        selected = [
            item
            for item in result.private_proposals
            if item.proposal_index == selected_proposal_index and item.proposal_sha256 == selected_hash
        ]
        if len(selected) != 1:
            raise ValueError(
                f"selected incumbent does not resolve to exactly one private proposal: {selected_hash}"
            )
        return selected
    if mode == "winner":
        accepted = [
            min(
                accepted,
                key=lambda item: (
                    item.preprocess_time_sec
                    + item.setup_time_sec
                    + item.solve_time_sec
                    + item.verify_time_sec
                ),
            )
        ]
    indices = {item.source_proposal_index for item in accepted}
    return [item for item in result.private_proposals if item.proposal_index in indices]


def _atomic_write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)

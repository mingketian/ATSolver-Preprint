"""Isolated deployment-only retiming for verified formal actions."""

from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated

RetimeMode = Literal["selected_incumbent", "winner", "feasible"]


def retime_campaign_tree(
    *,
    input_dir: Path,
    output_dir: Path,
    mode: RetimeMode,
    repeats: int,
    epsilon_b: float,
    worker_timeout_sec: float,
    bootstrap_samples: int,
    seed: int,
    implementation_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    if repeats < 2:
        raise ValueError("retiming requires at least two repetitions")
    if mode == "selected_incumbent" and not implementation_snapshot_sha256:
        raise ValueError(
            "claim-bearing selected-incumbent retiming requires a sealed implementation snapshot"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    campaign_bindings = []
    protocol_hashes: set[str] = set()
    tasks: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        if campaign.integrity_violations:
            raise ValueError(f"campaign integrity violations reject retiming: {campaign.campaign_id}")
        campaign_bindings.append(
            {
                "campaign_id": campaign.campaign_id,
                "campaign_sha256": canonical_sha256(campaign),
                "protocol_sha256": campaign.protocol_sha256,
            }
        )
        protocol_hashes.add(campaign.protocol_sha256)
        workload_by_id = {item.workload_id: item for item in campaign.private_workloads}
        for arm_id, isolated_rows in campaign.arm_results.items():
            for source_repetition, isolated in enumerate(isolated_rows):
                if isolated.result is None:
                    continue
                result = isolated.result
                workload = workload_by_id.get(result.run.workload_id)
                if workload is None:
                    raise ValueError(f"campaign lacks private workload descriptor for {result.run.workload_id}")
                selected = _selected_private_proposals(result, mode=mode)
                strategies = (
                    [selected]
                    if mode == "selected_incumbent" or workload.contract.regime == "Q"
                    else [[private_proposal] for private_proposal in selected]
                )
                for strategy in strategies:
                    if not strategy:
                        continue
                    retime_workload = workload.model_copy(
                        update={
                            "contract": workload.contract.model_copy(
                                update={
                                    "proposal_budget": len(strategy),
                                    "trusted_execution_budget": len(strategy),
                                }
                            )
                        }
                    )
                    responses = [item.proposal.model_dump_json() for item in strategy]
                    proposal_sha256s = [item.proposal_sha256 for item in strategy]
                    strategy_sha256 = canonical_sha256(proposal_sha256s)
                    for repeat in range(repeats):
                        identity = {
                            "campaign_id": campaign.campaign_id,
                            "workload_id": workload.workload_id,
                            "arm_id": arm_id,
                            "source_repetition": source_repetition,
                            "proposal_sha256": strategy_sha256,
                            "retime_repetition": repeat,
                        }
                        tasks.append(
                            {
                                **identity,
                                "task_sha256": canonical_sha256(identity),
                                "protocol_sha256": campaign.protocol_sha256,
                                "workload": retime_workload,
                                "responses": responses,
                                "selected_proposal_sha256s": proposal_sha256s,
                            }
                        )
    if not tasks:
        raise ValueError("no verified proposals were available for retiming")
    if len(protocol_hashes) != 1:
        raise ValueError(f"mixed protocol hashes reject retiming: {sorted(protocol_hashes)}")
    campaign_set_sha256 = canonical_sha256(
        sorted(campaign_bindings, key=lambda row: row["campaign_id"])
    )
    task_plan = [
        {key: task[key] for key in _TASK_IDENTITY_FIELDS + ("task_sha256",)} for task in tasks
    ]
    manifest = _bind_manifest(
        {
            "schema_version": 1,
            "mode": mode,
            "repeat_count": repeats,
            "epsilon_b": epsilon_b,
            "worker_timeout_sec": worker_timeout_sec,
            "protocol_sha256": next(iter(protocol_hashes)),
            "input_campaign_set_sha256": campaign_set_sha256,
            "task_plan_sha256": canonical_sha256(task_plan),
            "task_count": len(tasks),
            "implementation_snapshot_sha256": implementation_snapshot_sha256,
        }
    )
    manifest_path = output_dir / "retiming_run_manifest.json"
    _validate_or_write_manifest(manifest_path, manifest)
    checkpoint_path = output_dir / "retiming_checkpoint.jsonl"
    completed = _load_checkpoint(checkpoint_path, expected_task_sha256s={task["task_sha256"] for task in tasks})
    _write_progress(
        output_dir,
        status="running",
        completed_count=len(completed),
        task_count=len(tasks),
        manifest_sha256=manifest["manifest_sha256"],
    )
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        for task in tasks:
            task_sha256 = task["task_sha256"]
            if task_sha256 in completed:
                continue
            retimed = run_formal_workload_isolated(
                run_id=(
                    f"retime:{task['campaign_id']}:{task['arm_id']}:"
                    f"{task['source_repetition']}:{task['retime_repetition']}"
                ),
                protocol_sha256=task["protocol_sha256"],
                arm_id=task["arm_id"],
                workload=task["workload"],
                proposer=ScriptedFormalProposer(responses=task["responses"]),
                epsilon_b=epsilon_b,
                worker_timeout_sec=worker_timeout_sec,
            )
            executions = retimed.result.run.executions if retimed.result is not None else []
            execution_metrics = _deployment_execution_metrics(retimed, executions)
            row = {
                **{key: task[key] for key in _TASK_IDENTITY_FIELDS},
                "task_sha256": task_sha256,
                "selected_proposal_sha256s": ";".join(task["selected_proposal_sha256s"]),
                "selected_strategy_length": len(task["selected_proposal_sha256s"]),
                **execution_metrics,
                "peak_rss_bytes": retimed.worker_audit.peak_rss_bytes,
                "outer_worker_error": retimed.worker_error or "",
                "retiming_failure_class": _retiming_failure_class(retimed, executions),
            }
            checkpoint.write(json.dumps(row, sort_keys=True) + "\n")
            checkpoint.flush()
            os.fsync(checkpoint.fileno())
            completed[task_sha256] = row
            _write_progress(
                output_dir,
                status="running",
                completed_count=len(completed),
                task_count=len(tasks),
                manifest_sha256=manifest["manifest_sha256"],
                current_task_sha256=task_sha256,
            )
    raw_rows = [completed[task["task_sha256"]] for task in tasks]
    _write_csv(output_dir / "retiming_raw.csv", raw_rows)
    summaries = _summarize(raw_rows, bootstrap_samples=bootstrap_samples, seed=seed)
    _write_csv(output_dir / "retiming_summary.csv", summaries)
    deployment_winners = _select_fresh_worker_winners(
        summaries,
        require_all_repeats=mode != "selected_incumbent",
    )
    _write_csv(output_dir / "deployment_winners.csv", deployment_winners)
    candidate_groups = {
        (
            str(row["campaign_id"]),
            str(row["workload_id"]),
            str(row["arm_id"]),
            int(row["source_repetition"]),
        )
        for row in summaries
    }
    winner_groups = {
        (
            str(row["campaign_id"]),
            str(row["workload_id"]),
            str(row["arm_id"]),
            int(row["source_repetition"]),
        )
        for row in deployment_winners
    }
    payload = {
        "mode": mode,
        "repeat_count": repeats,
        "raw_run_count": len(raw_rows),
        "candidate_count": len(summaries),
        "all_retimed_runs_satisfied": all(bool(row["satisfied"]) for row in raw_rows),
        "protocol_sha256": next(iter(protocol_hashes)),
        "input_campaign_set_sha256": campaign_set_sha256,
        "retiming_run_manifest_sha256": manifest["manifest_sha256"],
        "implementation_snapshot_sha256": implementation_snapshot_sha256,
        "raw_rows_sha256": canonical_sha256(raw_rows),
        "summary_rows_sha256": canonical_sha256(summaries),
        "summary": summaries,
        "deployment_winners": deployment_winners,
        "deployment_winners_sha256": canonical_sha256(deployment_winners),
        "all_candidate_groups_have_stable_winner": candidate_groups == winner_groups,
        "deployment_selection_basis": (
            "online_selected_incumbent_success_rate_and_median_over_successful_repeats"
            if mode == "selected_incumbent"
            else "lowest_fresh_worker_median_among_candidates_accepted_in_every_retiming_repeat"
        ),
    }
    payload["retiming_sha256"] = canonical_sha256(payload)
    (output_dir / "retiming_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_progress(
        output_dir,
        status="complete",
        completed_count=len(completed),
        task_count=len(tasks),
        manifest_sha256=manifest["manifest_sha256"],
    )
    return payload


_TASK_IDENTITY_FIELDS = (
    "campaign_id",
    "workload_id",
    "arm_id",
    "source_repetition",
    "proposal_sha256",
    "retime_repetition",
)


def _select_fresh_worker_winners(
    summaries: list[dict[str, Any]],
    *,
    require_all_repeats: bool = True,
) -> list[dict[str, Any]]:
    """Bind repeated deployment telemetry without redefining online success."""
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        grouped[
            (
                str(row["campaign_id"]),
                str(row["workload_id"]),
                str(row["arm_id"]),
                int(row["source_repetition"]),
            )
        ].append(row)
    winners: list[dict[str, Any]] = []
    for key, candidates in sorted(grouped.items()):
        eligible = [
            row
            for row in candidates
            if row["median_deployment_time_sec"] is not None
            and (
                not require_all_repeats
                or int(row["satisfied_count"]) == int(row["repeat_count"])
            )
        ]
        if not eligible:
            continue
        winner = min(
            eligible,
            key=lambda row: (
                float(row["median_deployment_time_sec"]),
                str(row["proposal_sha256"]),
            ),
        )
        winners.append(
            {
                "campaign_id": key[0],
                "workload_id": key[1],
                "arm_id": key[2],
                "source_repetition": key[3],
                "proposal_sha256": winner["proposal_sha256"],
                "median_deployment_time_sec": winner["median_deployment_time_sec"],
                "median_ci_low_sec": winner["median_ci_low_sec"],
                "median_ci_high_sec": winner["median_ci_high_sec"],
                "repeat_count": winner["repeat_count"],
                "satisfied_count": winner["satisfied_count"],
                "deployment_reliability_rate": (
                    int(winner["satisfied_count"]) / int(winner["repeat_count"])
                ),
                "selection_basis": (
                    "online_selected_incumbent_median_over_successful_repeats"
                    if not require_all_repeats
                    else "fresh_worker_median_all_repeats_satisfied"
                ),
            }
        )
    return winners


def _execution_component_cost_or_none(execution) -> float | None:
    if execution is None or not execution.accepted:
        return None
    values = (
        execution.preprocess_time_sec,
        execution.setup_time_sec,
        execution.solve_time_sec,
        execution.verify_time_sec,
    )
    if any(value is None for value in values):
        return None
    return sum(float(value) for value in values if value is not None)


def _deployment_execution_metrics(retimed, executions) -> dict[str, Any]:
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
    failure_labels = sorted(
        {str(item.failure_label) for item in executions if item.failure_label}
    )
    error_types = sorted(
        {str(item.action_worker_error_type) for item in executions if item.action_worker_error_type}
    )
    exitcodes = sorted(
        {
            int(item.action_worker_exitcode)
            for item in executions
            if item.action_worker_exitcode is not None
        }
    )
    return {
        "satisfied": satisfied,
        "accepted": satisfied,
        "failure_label": ";".join(failure_labels) or None,
        "true_relative_residual": _max_optional(executions, "true_relative_residual"),
        **components,
        "deployment_time_sec": deployment_time,
        "matvec_count": sum(int(item.matvec_count or 0) for item in executions),
        "preconditioner_apply_count": sum(
            int(item.preconditioner_apply_count or 0) for item in executions
        ),
        "factor_nnz": _max_optional(executions, "factor_nnz"),
        "fill_ratio": _max_optional(executions, "fill_ratio"),
        "action_peak_rss_bytes": _max_optional(executions, "peak_rss_bytes"),
        "baseline_rss_bytes": _max_optional(executions, "baseline_rss_bytes"),
        "incremental_peak_rss_bytes": _max_optional(
            executions, "incremental_peak_rss_bytes"
        ),
        "memory_estimate_bytes": _max_optional(executions, "memory_estimate_bytes"),
        "action_worker_wall_time_sec": _sum_complete(
            executions, "action_worker_wall_time_sec"
        ),
        "action_worker_startup_time_sec": _sum_complete(
            executions, "action_worker_startup_time_sec"
        ),
        "action_worker_numerical_time_sec": _sum_complete(
            executions, "action_worker_numerical_time_sec"
        ),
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


def _selected_private_proposals(result, *, mode: RetimeMode):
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
                        "selected deployment sequence lacks private replay material: "
                        f"{selected_hash}"
                    )
                selected.append(proposal)
            return selected
        selected_hash = result.accepted_action_sha256
        if not selected_hash:
            raise ValueError("satisfied run is missing its selected incumbent hash")
        selected_executions = [
            execution
            for execution in accepted
            if execution.action_sha256 == selected_hash
        ]
        if len(selected_executions) != 1:
            raise ValueError(
                "selected incumbent does not resolve to exactly one accepted execution: "
                f"{selected_hash}"
            )
        selected_proposal_index = selected_executions[0].source_proposal_index
        selected = [
            item
            for item in result.private_proposals
            if item.proposal_index == selected_proposal_index
            and item.proposal_sha256 == selected_hash
        ]
        if len(selected) != 1:
            raise ValueError(
                "selected incumbent does not resolve to exactly one private proposal: "
                f"{selected_hash}"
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


def _retiming_failure_class(retimed, executions) -> str:
    if retimed.worker_error:
        return f"outer_worker:{retimed.worker_error}"
    if retimed.result is None:
        return "outer_worker:no_result"
    if not executions:
        return "runtime:no_execution"
    if any(execution.action_worker_timed_out for execution in executions):
        return "action_worker:timeout"
    native_exit = next(
        (
            execution.action_worker_exitcode
            for execution in executions
            if execution.action_worker_exitcode not in (None, 0)
        ),
        None,
    )
    if native_exit is not None:
        return f"action_worker:native_exit:{native_exit}"
    error_type = next(
        (
            execution.action_worker_error_type
            for execution in executions
            if execution.action_worker_error_type
        ),
        None,
    )
    if error_type:
        return f"action_worker:{error_type}"
    rejected = next((execution for execution in executions if not execution.accepted), None)
    if rejected is not None:
        return f"verifier:{rejected.failure_label or 'contract_rejection'}"
    if not retimed.result.satisfied:
        return "runtime:workload_unsatisfied"
    return ""


def _bind_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    bound = dict(payload)
    bound["manifest_sha256"] = canonical_sha256(payload)
    return bound


def _validate_or_write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError("retiming resume manifest does not match the requested run")
        return
    if (path.parent / "retiming_checkpoint.jsonl").exists():
        raise ValueError("retiming checkpoint exists without a bound run manifest")
    _atomic_write_json(path, manifest)


def _load_checkpoint(
    path: Path, *, expected_task_sha256s: set[str]
) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid retiming checkpoint line {line_number}: {exc}") from exc
        task_sha256 = str(row.get("task_sha256") or "")
        if task_sha256 not in expected_task_sha256s:
            raise ValueError(f"retiming checkpoint contains an unexpected task: {task_sha256}")
        if task_sha256 in completed:
            raise ValueError(f"retiming checkpoint contains a duplicate task: {task_sha256}")
        completed[task_sha256] = row
    return completed


def _write_progress(
    output_dir: Path,
    *,
    status: str,
    completed_count: int,
    task_count: int,
    manifest_sha256: str,
    current_task_sha256: str | None = None,
) -> None:
    _atomic_write_json(
        output_dir / "retiming_progress.json",
        {
            "status": status,
            "completed_count": completed_count,
            "task_count": task_count,
            "remaining_count": task_count - completed_count,
            "manifest_sha256": manifest_sha256,
            "current_task_sha256": current_task_sha256,
        },
    )


def _atomic_write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _summarize(rows: list[dict[str, Any]], *, bootstrap_samples: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["campaign_id"]),
                str(row["workload_id"]),
                str(row["arm_id"]),
                int(row["source_repetition"]),
                str(row["proposal_sha256"]),
            )
        ].append(row)
    summaries = []
    for key, group in sorted(grouped.items()):
        values = np.asarray(
            [float(row["deployment_time_sec"]) for row in group if row["deployment_time_sec"] is not None],
            dtype=float,
        )
        low, high = _bootstrap_median_ci(values, samples=bootstrap_samples, seed=seed)
        summaries.append(
            {
                "campaign_id": key[0],
                "workload_id": key[1],
                "arm_id": key[2],
                "source_repetition": key[3],
                "proposal_sha256": key[4],
                "repeat_count": len(group),
                "satisfied_count": sum(bool(row["satisfied"]) for row in group),
                "median_deployment_time_sec": float(np.median(values)) if len(values) else None,
                "median_ci_low_sec": low,
                "median_ci_high_sec": high,
                "timing_resolution_warning": bool(len(values) and float(np.median(values)) < 1e-4),
                "peak_rss_bytes_max": max((int(row["peak_rss_bytes"] or 0) for row in group), default=0),
            }
        )
    return summaries


def _bootstrap_median_ci(values: np.ndarray, *, samples: int, seed: int) -> tuple[float | None, float | None]:
    if not len(values):
        return None, None
    rng = random.Random(seed)
    medians = [
        float(np.median([values[rng.randrange(len(values))] for _ in range(len(values))]))
        for _ in range(max(1, samples))
    ]
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

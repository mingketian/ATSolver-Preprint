"""Independent offline integration checks for Task 01 launch/resume safety."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_six_slot as cli
from agentic_solver.formal_protocol import rebuttal_feedback
from agentic_solver.formal_protocol.schemas import FormalWorkerAudit, IsolatedFormalWorkloadResult
from test_rebuttal_six_slot_runtime import _action, _outcome, _run, _workload


@pytest.fixture
def bound_task(monkeypatch, tmp_path):
    workload = _workload()
    arm = "atsolver_full"
    result, _ = _run(monkeypatch, [_action()], [_outcome(1.0)], workload=workload)
    tid = cli.task_id(workload.workload_id, 0, arm)
    result = result.model_copy(update={"run": result.run.model_copy(update={"arm_id": arm, "run_id": tid})})
    isolated = IsolatedFormalWorkloadResult(
        result=result,
        worker_audit=FormalWorkerAudit(environment_fingerprint_sha256="e" * 64, wall_time_sec=1.01),
    )
    input_audit = {"matrix_sha256": "m" * 64, "rhs_sha256": "r" * 64}
    plan = {
        "protocol_sha256": "a" * 64,
        "source_snapshot_sha256": "s" * 64,
        "native_binding": {},
        "input_audits": {workload.workload_id: input_audit},
        "provider": {"provider": "openai"},
        "epsilon_b": 1e-15,
        "worker_timeout_sec": 30.0,
    }
    monkeypatch.setattr(cli, "validate_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "native_binding", lambda: {})
    monkeypatch.setattr(cli, "check_inputs", lambda _: {"ready": True, "inputs": plan["input_audits"]})
    monkeypatch.setattr(cli, "run_manifest", lambda *args: {})
    monkeypatch.setattr(cli, "task_order", lambda *args: [(workload.model_dump(mode="json"), 0, arm)])
    monkeypatch.setattr(cli, "prepare_input", lambda *args: ([], [], {}, input_audit))
    monkeypatch.setattr(cli, "enable_live_api_for_process", lambda: None)
    monkeypatch.setattr(cli, "live_provider_authorization", lambda _: SimpleNamespace(authorized=True))
    monkeypatch.setattr(cli, "client_for", lambda *args: object())
    monkeypatch.setattr(rebuttal_feedback, "AuditedFormalChatClient", lambda *args: object())
    monkeypatch.setattr(rebuttal_feedback, "make_rebuttal_proposer", lambda *args: object())
    directory = tmp_path / "tasks" / tid
    row = dict(
        cli.common_row(plan, workload, 0, arm, "formal"),
        status="completed",
        search=isolated.model_dump(mode="json"),
        selected_action_sha256=result.accepted_action_sha256,
        input_audit=input_audit,
    )
    return SimpleNamespace(
        plan=plan, workload=workload, arm=arm, output=tmp_path,
        directory=directory, row=row, isolated=isolated,
    )


def _save_search(task, row=None):
    task.directory.mkdir(parents=True, exist_ok=True)
    (task.directory / "search.json").write_text(json.dumps(row or task.row), encoding="utf-8")


def _valid_replay_record(task, repeat_index):
    replay_data = task.isolated.model_dump(mode="json")
    replay_data["result"]["run"]["run_id"] = f"replay-{task.directory.name}-{repeat_index}"
    replay = IsolatedFormalWorkloadResult.model_validate(replay_data)
    metrics = cli._deployment_execution_metrics(replay, replay.result.run.executions)
    fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
    metrics["deployment_time_sec"] = (
        sum(metrics[key] for key in fields)
        if metrics["accepted"] and all(metrics[key] is not None for key in fields)
        else None
    )
    return dict(
        cli.common_row(task.plan, task.workload, 0, task.arm, "formal"), **metrics,
        selected_action_sha256=task.row["selected_action_sha256"],
        repeat_index=repeat_index, warmup=repeat_index == 0, replay=replay_data,
    )


def _unexpected_worker(**_kwargs):
    raise AssertionError("invalid/replayed input reached a numerical worker")


def test_cli_passes_supported_stop_policy_and_preserves_full_controller(monkeypatch, bound_task):
    task = bound_task

    def capture_worker(**kwargs):
        assert kwargs["stop_policy"] == "trusted_admissibility"
        assert kwargs["selection_objective"] == "solve_time"
        assert kwargs["fixed_proposal_horizon"] is True
        assert kwargs["sequential_atsolver_protocol"] is not None
        assert kwargs["history_visibility"] == "structured"
        return task.isolated

    monkeypatch.setattr(cli, "run_formal_workload_isolated", capture_worker)
    cli.execute_searches(task.plan, task.output, "formal", True)
    assert cli.read_json(task.directory / "search.json")["status"] == "completed"


def test_nonempty_result_with_provider_failure_is_retained_as_infrastructure(monkeypatch, bound_task):
    task = bound_task
    result = task.isolated.result
    failed = result.run.proposals[0].model_copy(
        update={"proposal_index": 1, "terminal_outcome": "provider_failed", "parse_status": "not_received"}
    )
    changed = result.model_copy(update={"run": result.run.model_copy(update={"proposals": [*result.run.proposals, failed]})})
    isolated = task.isolated.model_copy(update={"result": changed})
    monkeypatch.setattr(cli, "run_formal_workload_isolated", lambda **kwargs: isolated)
    with pytest.raises(RuntimeError, match="infrastructure"):
        cli.execute_searches(task.plan, task.output, "formal", True)
    assert cli.read_json(task.directory / "search.json")["status"] == "infrastructure_error"


def test_replay_resume_rejects_previous_infrastructure_failure(monkeypatch, bound_task):
    task = bound_task
    _save_search(task)
    failed = task.isolated.model_copy(update={"worker_error": "worker_runtime_failure"})
    record = dict(
        cli.common_row(task.plan, task.workload, 0, task.arm, "formal"),
        selected_action_sha256=task.row["selected_action_sha256"],
        repeat_index=0, warmup=True, replay=failed.model_dump(mode="json"),
    )
    (task.directory / "replay-0.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="infrastructure"):
        cli.execute_replay(task.plan, task.output, "formal")


def test_replay_rejects_source_row_from_another_repetition(monkeypatch, bound_task):
    task = bound_task
    _save_search(task, dict(task.row, repetition=2))
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="binding|identity"):
        cli.execute_replay(task.plan, task.output, "formal")


def test_replay_checks_frozen_inputs_before_execution(monkeypatch, bound_task):
    task = bound_task
    _save_search(task)
    monkeypatch.setattr(cli, "check_inputs", lambda _: {"ready": True, "inputs": {"changed": {}}})
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="inputs"):
        cli.execute_replay(task.plan, task.output, "formal")


def test_replay_rehashes_selected_proposal_body(monkeypatch, bound_task):
    task = bound_task
    row = deepcopy(task.row)
    row["search"]["result"]["private_proposals"][0]["proposal"]["action"]["maxiter"] += 1
    _save_search(task, row)
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="hash|binding"):
        cli.execute_replay(task.plan, task.output, "formal")


@pytest.mark.parametrize("tampered_field", ["workload_id", "action_sha256"])
def test_replay_resume_rejects_changed_inner_result(monkeypatch, bound_task, tampered_field):
    task = bound_task
    _save_search(task)
    record = _valid_replay_record(task, 0)
    replay_data = record["replay"]
    if tampered_field == "workload_id":
        replay_data["result"]["run"]["workload_id"] = "another-workload"
    else:
        replay_data["result"]["run"]["executions"][0]["action_sha256"] = "f" * 64
    (task.directory / "replay-0.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="hash|binding|identity|action"):
        cli.execute_replay(task.plan, task.output, "formal")


def test_replay_resume_keeps_six_valid_completed_records(monkeypatch, bound_task):
    task = bound_task
    _save_search(task)
    for repeat_index in range(6):
        record = _valid_replay_record(task, repeat_index)
        (task.directory / f"replay-{repeat_index}.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    cli.execute_replay(task.plan, task.output, "formal")


@pytest.mark.parametrize("phase", ["solve_time_sec", "setup_time_sec", "preprocess_time_sec", "verify_time_sec"])
def test_replay_resume_rejects_changed_phase_summary(monkeypatch, bound_task, phase):
    task = bound_task
    _save_search(task)
    record = _valid_replay_record(task, 0)
    record[phase] += 0.1
    (task.directory / "replay-0.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(cli, "run_formal_workload_isolated", _unexpected_worker)
    with pytest.raises(ValueError, match="execution ledger"):
        cli.execute_replay(task.plan, task.output, "formal")


def test_task01_resume_rejects_different_input_pixels(bound_task):
    task = bound_task
    task.plan["schema_version"] = "atsolver-rebuttal-task01-v1"
    altered = deepcopy(task.row)
    altered["input_audit"]["images"] = {"structure_natural": "different-pixels"}
    with pytest.raises(ValueError, match="input audit"):
        cli.validate_search_row(altered, task.plan, task.workload, 0, task.arm, "formal")


def test_replay_summary_deployment_cannot_override_execution_phases(bound_task):
    task = bound_task
    row = _valid_replay_record(task, 0)
    row["deployment_time_sec"] += 1
    expected = dict(cli.common_row(task.plan, task.workload, 0, task.arm, "formal"),
                    selected_action_sha256=task.row["selected_action_sha256"],
                    repeat_index=0, warmup=True)
    with pytest.raises(ValueError, match="deployment summary"):
        cli.validate_replay_row(row, expected)


def test_cli_summarize_checks_raw_replay_ledger_before_analysis(bound_task):
    task = bound_task
    _save_search(task)
    manifest = dict(task.plan, run_kind="formal", arms=[task.arm], repetitions=[0],
                    workloads=[task.workload.model_dump(mode="json")])
    (task.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    row = _valid_replay_record(task, 0)
    row["solve_time_sec"] += 1
    (task.directory / "replay-0.json").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="execution ledger"):
        cli.summarize(task.output)
    assert not (task.output / "summary.json").exists()

"""Real runtime ledgers through summaries and cost import, without providers."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from agentic_solver.cli import run_rebuttal_matched as cli
from agentic_solver.formal_protocol import unified_runtime as runtime
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.rebuttal_cost_analysis import analyze_cost_document, import_matched, import_task01
from agentic_solver.formal_protocol.schemas import FormalWorkload, FormalWorkerAudit, IsolatedFormalWorkloadResult
from test_rebuttal_matched_analysis import _isolated, m_records  # noqa: F401
from test_rebuttal_matched_runtime import FinalizingProposer, _presets, native_m_loop  # noqa: F401
from test_rebuttal_cli_runtime_review import bound_task  # noqa: F401


def _write_records(directory, records):
    (directory / "manifest.json").write_text(json.dumps(records["manifest"]), encoding="utf-8")
    for row in records["rows"]:
        folder = directory / "tasks" / cli.base.task_id(row["workload_id"], row["repetition"], row["arm"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "search.json").write_text(json.dumps(row), encoding="utf-8")
    for row in records["replays"]:
        folder = directory / "tasks" / cli.base.task_id(row["workload_id"], row["repetition"], row["arm"])
        (folder / f"replay-{row['repeat_index']}.json").write_text(json.dumps(row), encoding="utf-8")


@pytest.fixture
def optional_m_records(m_records, native_m_loop):
    """Explicitly assign optional controls only for the mixed-failure coverage.

    The regular M fixture retains the two-arm production default. Optional
    controls receive real offline runtime ledgers here; the test below replaces
    SMAC by an infrastructure failure and removes random to model an unrun arm.
    """
    records = deepcopy(m_records)
    manifest = records["manifest"]
    manifest["arms"] = list(cli.M_ARMS) + list(cli.M_OPTIONAL_ARMS)
    cli.validate_study_arms("m-presets", manifest["arms"])
    run, _ = native_m_loop
    workload = FormalWorkload.model_validate(manifest["workloads"][0])
    presets = _presets(workload)
    allowed = tuple(formal_proposal_sha256(p) for p in presets.values())
    proposals = [presets[key].model_dump_json() for key in ("gmres_none", "gmres_ilu", "gmres_amg")]
    for arm in cli.M_OPTIONAL_ARMS:
        tid = cli.base.task_id(workload.workload_id, 0, arm)
        result = run(workload, FinalizingProposer(proposals), allowed=allowed)
        isolated = _isolated(result, arm=arm, run_id=tid)
        records["rows"].append(dict(
            cli.base.common_row(manifest, workload, 0, arm, "smoke"), status="completed",
            search=isolated.model_dump(mode="json"), selected_action_sha256=result.accepted_action_sha256,
            input_preparation_time_sec=0.01,
            search_wall_time_sec=0.01 + result.run.physical_cost.workload_wall_time_sec,
        ))
    return records


def _reject_native_candidates(monkeypatch, rejected_indices=None):
    """Keep actual runtime/ledger code, inject only the numerical worker result."""
    original = runtime.TrustedWorkloadWorkerSession.execute
    counter = [0]

    def rejected(session, proposal):
        evidence = original(session, proposal)
        index = counter[0]
        counter[0] += 1
        if rejected_indices is not None and index not in rejected_indices:
            return evidence
        public_result = deepcopy(evidence.public_result)
        public_result.update(contract_satisfied=False, coverage_satisfied=False,
                             coverage=0.0, accepted_rhs_count=0, terminal_reason="not_converged")
        card = deepcopy(evidence.public_card)
        card["verified_feedback"]["latest_action"]["failure"] = {"failure_type": "not_converged"}
        return replace(evidence, public_result=public_result, public_card=card,
                       action_rhs_results=tuple(dict(row, accepted=False, status="not_converged",
                                                     true_relative_residual=0.1)
                                                for row in evidence.action_rhs_results))

    monkeypatch.setattr(runtime.TrustedWorkloadWorkerSession, "execute", rejected)
    return original


def test_mixed_numerical_infrastructure_and_unrun_searches_reach_cost_without_dropped_pairs(
    optional_m_records, native_m_loop, monkeypatch, tmp_path,
):
    run, _ = native_m_loop
    records = deepcopy(optional_m_records)
    workload = FormalWorkload.model_validate(records["manifest"]["workloads"][0])
    presets = _presets(workload)
    allowed = tuple(formal_proposal_sha256(p) for p in presets.values())
    _reject_native_candidates(monkeypatch)
    failed = run(workload, FinalizingProposer([presets[key].model_dump_json()
                                             for key in ("gmres_none", "gmres_ilu", "gmres_amg")]),
                 allowed=allowed)
    assert failed.satisfied is False and failed.accepted_action_sha256 is None
    assert len(failed.run.executions) == 3
    model_row = next(row for row in records["rows"] if row["arm"] == "model_based")
    isolated = _isolated(failed, arm="model_based", run_id="failed-model-based")
    model_row.update(search=isolated.model_dump(mode="json"), selected_action_sha256=None,
                     search_wall_time_sec=0.01 + failed.run.physical_cost.workload_wall_time_sec)
    infra_row = next(row for row in records["rows"] if row["arm"] == "smac")
    infra_row.update(status="infrastructure_error", selected_action_sha256=None,
                     search=IsolatedFormalWorkloadResult(result=None, worker_error="worker_runtime_failure",
                         worker_audit=FormalWorkerAudit(environment_fingerprint_sha256="a" * 64,
                                                       wall_time_sec=0.3)).model_dump(mode="json"),
                     search_wall_time_sec=0.31)
    records["rows"] = [row for row in records["rows"] if row["arm"] != "random"]
    records["replays"] = [row for row in records["replays"] if row["arm"] == "restricted_atsolver"]
    _write_records(tmp_path, records)
    summary = cli.summarize(tmp_path)
    assert summary["expected_tasks"] == 4 and summary["completed_tasks"] == 2
    assert summary["replay_status"]["model_based"] == {"search_rejected": 1}
    assert summary["replay_status"]["smac"] == {"search_unknown": 1}
    assert summary["replay_status"]["random"] == {"search_unknown": 1}
    model = summary["by_rhs_count"]["2"]["arms"]["model_based"]
    assert model["rejected_runs"] == 1 and model["unknown_runs"] == 0
    assert model["metrics"]["execution_count"]["median_of_known"] == 3
    for arm, outcome in (("model_based", "a_only"), ("smac", "unknown"), ("random", "unknown")):
        normalized = import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b=arm)
        report = analyze_cost_document(normalized)["break_even"]
        assert report["assigned_pairs"] == 1 and report["outcome_cells"][outcome] == 1
        assert report["records"][0]["fresh_deployment"] is None
        b_cost = report["all_assigned_search_costs"]["b"]["cumulative_run_search_wall_sec"]
        assert (b_cost["complete_total"] is None) == (arm == "random")
    assert import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based")[
        "break_even_pairs"][0]["b"]["provider_cost_usd"] == 0


@pytest.mark.parametrize("failed_index", [0, 3])
def test_rejected_warmup_or_measurement_is_retained_on_resume_and_blocks_speed_claims(
    m_records, native_m_loop, monkeypatch, tmp_path, failed_index,
):
    run, sessions = native_m_loop
    records = deepcopy(m_records)
    workload = FormalWorkload.model_validate(records["manifest"]["workloads"][0])
    row = next(row for row in records["rows"] if row["arm"] == "model_based")
    selected = next(p for p in _presets(workload).values()
                    if formal_proposal_sha256(p) == row["selected_action_sha256"])
    replay_workload = workload.model_copy(update={"contract": workload.contract.model_copy(
        update={"proposal_budget": 1, "trusted_execution_budget": 1})})
    _reject_native_candidates(monkeypatch)
    failed = run(replay_workload, FinalizingProposer([selected.model_dump_json()]),
                 allowed=(row["selected_action_sha256"],))
    isolated = _isolated(failed, arm="model_based", run_id=f"failed-replay-{failed_index}")
    metrics = cli._deployment_execution_metrics(isolated, failed.run.executions)
    metrics["deployment_time_sec"] = None
    target = next(r for r in records["replays"] if r["arm"] == "model_based" and r["repeat_index"] == failed_index)
    target.update(metrics, replay=isolated.model_dump(mode="json"))
    _write_records(tmp_path, records)
    monkeypatch.setattr(cli, "selected_tasks", lambda *args: [
        (workload.model_dump(mode="json"), 0, "model_based")])
    monkeypatch.setattr(cli, "preflight_execution", lambda *args: None)
    monkeypatch.setattr(cli, "run_manifest", lambda *args: None)

    def no_worker(**kwargs):
        raise AssertionError("Completed numerical rejection must not be retried on resume")

    monkeypatch.setattr(cli, "run_formal_workload_isolated", no_worker)
    before = len(sessions)
    cli.execute_replay(records["manifest"], tmp_path, "smoke", ["model_based"])
    assert len(sessions) == before
    summary = cli.summarize(tmp_path)
    assert summary["replay_status"]["model_based"] == {"replay_rejected": 1}
    assert summary["by_rhs_count"]["2"]["arms"]["model_based"]["accepted_runs"] == 1
    report = analyze_cost_document(import_matched(
        tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based"))["break_even"]
    assert report["outcome_cells"]["both_accepted"] == 1
    assert report["records"][0]["fresh_deployment"] is None


@pytest.mark.parametrize("study", ["m-presets", "s-parameters"])
@pytest.mark.parametrize("all_failed", [False, True])
def test_real_smac_mixed_and_all_failed_ledgers_replay_summary_cost_roundtrip(
    m_records, native_m_loop, monkeypatch, tmp_path, study, all_failed,
):
    """Use real pinned ask/tell, not prebuilt optimizer feedback or search JSON."""
    from agentic_solver.formal_protocol.rebuttal_smac import (
        FinitePresetSMACProposer, ParameterSMACProposer, SharedParameterDomain,
    )

    pytest.importorskip("smac")
    is_m = study == "m-presets"
    arm, horizon = ("smac", 3) if is_m else ("smac_parameters", 6)
    manifest = deepcopy(m_records["manifest"])
    data = deepcopy(manifest["workloads"][0])
    if not is_m:
        data["contract"].update(regime="S", rhs_count=1, proposal_budget=6,
                                trusted_execution_budget=6, allow_direct=False,
                                available_backends=["hypre_native_session"])
        data["rhs_seeds"] = [0]
    workload = FormalWorkload.model_validate(data)
    card, _, _, _, audit = cli.prepare_input({"study_kind": study, "horizon": horizon},
                                           workload, evidence=False)
    assigned_arms = list(cli.M_ARMS) + list(cli.M_OPTIONAL_ARMS) if is_m else list(cli.S_ARMS)
    cli.validate_study_arms(study, assigned_arms)
    manifest.update(study_kind=study, arms=assigned_arms,
                    workloads=[data], input_audits={workload.workload_id: audit})
    trace = tmp_path / "optimizer.jsonl"
    presets = _presets(workload) if is_m else None
    proposer = (FinitePresetSMACProposer(presets, budget=horizon, trace_path=trace)
                if is_m else ParameterSMACProposer(SharedParameterDomain.from_card(card), trace_path=trace))
    original = _reject_native_candidates(monkeypatch, None if all_failed else {0, 2, 4})
    result = runtime.run_formal_workload(
        run_id="offline-mixed-smac", protocol_sha256=manifest["protocol_sha256"], arm_id=arm,
        workload=workload, proposer=proposer, epsilon_b=1e-30, history_visibility="structured",
        stop_on_first_accepted=False, stop_policy="trusted_admissibility", fixed_proposal_horizon=True,
        selection_objective="deployment_time" if is_m else "solve_time",
        allowed_action_sha256s=tuple(formal_proposal_sha256(p) for p in presets.values()) if is_m else None,
    )
    assert len(result.run.proposals) == len(result.run.executions) == horizon
    assert result.satisfied is (not all_failed)
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    tells = [event for event in events if event["event"] == "tell"]
    assert len(tells) == horizon
    assert sum(event["accepted"] for event in tells) == (0 if all_failed else horizon // 2)
    assert all(event["objective_cost_sec"] == 1e6 for event in tells if not event["accepted"])
    isolated = _isolated(result, arm=arm, run_id="offline-mixed-smac")
    row = dict(cli.base.common_row(manifest, workload, 0, arm, "smoke"), status="completed",
               search=isolated.model_dump(mode="json"), selected_action_sha256=result.accepted_action_sha256,
               input_preparation_time_sec=0.01,
               search_wall_time_sec=0.01 + result.run.physical_cost.workload_wall_time_sec)
    records = {"manifest": manifest, "rows": [row], "replays": []}
    _write_records(tmp_path, records)
    monkeypatch.setattr(runtime.TrustedWorkloadWorkerSession, "execute", original)
    monkeypatch.setattr(cli, "selected_tasks", lambda *args: [(data, 0, arm)])
    monkeypatch.setattr(cli, "preflight_execution", lambda *args: None)
    monkeypatch.setattr(cli, "run_manifest", lambda *args: None)
    manifest.update(epsilon_b=1e-30, worker_timeout_sec=120,
                    selection_objective="deployment_time" if is_m else "solve_time")

    def replay_worker(**kwargs):
        kwargs.pop("worker_timeout_sec")
        replay = runtime.run_formal_workload(**kwargs)
        return _isolated(replay, arm=arm, run_id=kwargs["run_id"])

    monkeypatch.setattr(cli, "run_formal_workload_isolated", replay_worker)
    cli.execute_replay(manifest, tmp_path, "smoke", [arm])
    summary = cli.summarize(tmp_path)
    expected_status = "search_rejected" if all_failed else "stable"
    assert summary["replay_status"][arm] == {expected_status: 1}
    imported = import_matched(tmp_path, rhs_count=workload.contract.rhs_count,
                              arm_a=manifest["arms"][0], arm_b=arm)
    b = imported["break_even_pairs"][0]["b"]
    assert b["outcome"] == ("failed" if all_failed else "accepted")
    assert b["provider_cost_usd"] == 0
    assert (b["timing"]["fresh_verified_deployment_time_sec"] is None) == all_failed
    report = analyze_cost_document(imported)["break_even"]
    assert report["assigned_pairs"] == 1 and report["outcome_cells"]["unknown"] == 1
    # The million-second surrogate failure penalty is never a measured cost.
    assert report["all_assigned_search_costs"]["b"]["cumulative_run_search_wall_sec"]["complete_total"] < 1e6


def test_task1_failed_search_selected_none_and_worker_failure_survive_summary_cost_pipeline(
    bound_task, monkeypatch,
):
    from agentic_solver.formal_protocol.rebuttal_analysis import ARMS
    from test_rebuttal_six_slot_runtime import _action, _outcome, _run

    task = bound_task
    manifest = dict(task.plan, schema_version="atsolver-rebuttal-task01-v1", run_kind="formal",
                    arms=list(ARMS), repetitions=[0], workloads=[task.workload.model_dump(mode="json")])
    manifest["workloads"][0]["provenance_sha256s"] = ["e" * 64]
    outcome = _outcome(0.5, setup=0.1, verify=0.01)
    outcome = replace(outcome, accepted=False, failure_label="not_converged",
                      worst_true_relative_residual=0.1,
                      feedback=dict(outcome.feedback, accepted=False, failure_label="not_converged",
                                    true_relative_residual=0.1, achieved_coverage=0.0))
    failed, calls = _run(monkeypatch, [_action(i) for i in range(6)], [outcome] * 6,
                         workload=task.workload, fixed_proposal_horizon=True, stop_on_first_accepted=False)
    assert len(calls) == 6 and failed.satisfied is False and failed.accepted_action_sha256 is None
    failed = _isolated(failed, arm="tried_list", run_id="task1-failed")
    failed_row = dict(cli.base.common_row(manifest, task.workload, 0, "tried_list", "formal"),
                      input_audit=task.row["input_audit"], status="completed",
                      search=failed.model_dump(mode="json"), selected_action_sha256=None,
                      input_preparation_time_sec=0.01,
                      search_wall_time_sec=0.01 + failed.result.run.physical_cost.workload_wall_time_sec)
    infra = IsolatedFormalWorkloadResult(result=None, worker_error="worker_runtime_failure",
        worker_audit=FormalWorkerAudit(environment_fingerprint_sha256="e" * 64, wall_time_sec=0.3))
    infra_row = dict(cli.base.common_row(manifest, task.workload, 0, "scalar", "formal"),
                     input_audit=task.row["input_audit"], status="infrastructure_error",
                     search=infra.model_dump(mode="json"), selected_action_sha256=None,
                     input_preparation_time_sec=0.01, search_wall_time_sec=0.31)
    good_row = dict(task.row, search_wall_time_sec=1.02, input_preparation_time_sec=0.01)
    _write_records(task.output, {"manifest": manifest, "rows": [good_row, failed_row, infra_row], "replays": []})
    summary = cli.base.summarize(task.output)
    assert summary["arms"]["tried_list"]["rejected_runs"] == 1
    assert summary["arms"]["scalar"]["infrastructure_error_runs"] == 1
    assert summary["arms"]["independent"]["missing_runs"] == 1
    assert summary["arms"]["tried_list"]["metrics"]["execution_count"]["median_of_known"] == 6
    for arm, cell in (("tried_list", "a_only"), ("scalar", "unknown"), ("independent", "unknown")):
        report = analyze_cost_document(import_task01(task.output, arm_b=arm))["break_even"]
        assert report["assigned_pairs"] == 1 and report["outcome_cells"][cell] == 1
        assert report["records"][0]["fresh_deployment"] is None
        total = report["all_assigned_search_costs"]["b"]["cumulative_run_search_wall_sec"]["complete_total"]
        assert (total is None) == (arm == "independent")

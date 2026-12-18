"""End-to-end JSON summaries of actual M runtime records (offline worker only)."""

from __future__ import annotations

from copy import deepcopy
import json
import statistics

import pytest

from agentic_solver.cli import run_rebuttal_matched as cli
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.rebuttal_matched_analysis import analyze_matched
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics
from agentic_solver.formal_protocol.schemas import FormalWorkload, FormalWorkerAudit, IsolatedFormalWorkloadResult
from test_rebuttal_matched_runtime import FinalizingProposer, _presets, m_workload, native_m_loop


def _isolated(result, *, arm, run_id):
    run = result.run.model_copy(update={"arm_id": arm, "run_id": run_id})
    result = result.model_copy(update={"run": run})
    return IsolatedFormalWorkloadResult(result=result, worker_audit=FormalWorkerAudit(
        environment_fingerprint_sha256="a" * 64, wall_time_sec=run.physical_cost.workload_wall_time_sec))


@pytest.fixture
def m_records(native_m_loop):
    run, _ = native_m_loop
    workload = m_workload()
    presets = _presets(workload)
    proposals = [presets[key] for key in ("gmres_none", "gmres_ilu", "gmres_amg")]
    allowed = tuple(formal_proposal_sha256(item) for item in presets.values())
    manifest = {
        "schema_version": cli.SCHEMA, "study_kind": "m-presets", "run_kind": "smoke",
        "protocol_sha256": "a" * 64, "source_snapshot_sha256": "b" * 64,
        "arms": cli.M_ARMS, "repetitions": [0], "order_seed": 20261108,
        "workloads": [workload.model_dump(mode="json")],
        "input_audits": {workload.workload_id: {"legal_preset_hashes": {
            key: formal_proposal_sha256(item) for key, item in presets.items()}}},
        "definitions": {"search": "input plus isolated search", "priors": "frozen offline fixture"},
    }
    rows = []
    for arm in cli.M_ARMS:
        tid = cli.base.task_id(workload.workload_id, 0, arm)
        result = run(workload, FinalizingProposer([item.model_dump_json() for item in proposals]), allowed=allowed)
        isolated = _isolated(result, arm=arm, run_id=tid)
        rows.append(dict(
            cli.base.common_row(manifest, workload, 0, arm, "smoke"), status="completed",
            search=isolated.model_dump(mode="json"), selected_action_sha256=result.accepted_action_sha256,
            input_preparation_time_sec=0.01,
            search_wall_time_sec=0.01 + result.run.physical_cost.workload_wall_time_sec,
        ))
    replays = []
    replay_workload = workload.model_copy(update={"contract": workload.contract.model_copy(
        update={"proposal_budget": 1, "trusted_execution_budget": 1})})
    for repeat_index in range(6):
        for row in rows:
            arm = row["arm"]
            selected = next(item for item in proposals if formal_proposal_sha256(item) == row["selected_action_sha256"])
            result = run(replay_workload, FinalizingProposer([selected.model_dump_json()]),
                         allowed=(row["selected_action_sha256"],))
            replay = _isolated(result, arm=arm, run_id=f"replay-{arm}-{repeat_index}")
            metrics = _deployment_execution_metrics(replay, replay.result.run.executions)
            metrics["deployment_time_sec"] = sum(metrics[key] for key in (
                "preprocess_time_sec", "setup_time_sec", "solve_time_sec"))
            replays.append(dict(
                cli.base.common_row(manifest, workload, 0, arm, "smoke"), **metrics,
                selected_action_sha256=row["selected_action_sha256"], repeat_index=repeat_index,
                warmup=repeat_index == 0, replay=replay.model_dump(mode="json"),
            ))
    # Assert the actual saved JSON representation, not in-memory model behavior.
    return json.loads(json.dumps({"manifest": manifest, "rows": rows, "replays": replays}))


def _report(records, replays=None):
    return analyze_matched(records["manifest"], records["rows"],
                           records["replays"] if replays is None else replays, bootstrap_samples=10)


def test_known_m_runtime_searches_have_paired_deployment_with_pending_replays(m_records):
    report = _report(m_records, [])
    assert report["expected_tasks"] == report["recorded_tasks"] == report["completed_tasks"] == 2
    group = report["by_rhs_count"]["2"]
    for arm in cli.M_ARMS:
        assert group["arms"][arm]["accepted_runs"] == 1
        assert group["arms"][arm]["acceptance_rate"] == 1.0
        assert report["replay_status"][arm] == {"pending": 1}
    a, b = m_records["rows"][:2]
    costs = [row["search"]["result"]["cost_summary"]["online_selected_deployment_time_sec"] for row in (a, b)]
    contrast = group["contrasts"]["restricted_atsolver_vs_model_based"]
    assert contrast["in_search_deployment"]["paired_runs"] == 1
    assert contrast["in_search_deployment"]["geometric_mean_matrix_median_ratio"] == pytest.approx(costs[0] / costs[1])
    assert contrast["replay_timing"]["deployment_time_sec"]["paired_runs"] == 0


def test_full_one_plus_five_replays_use_exact_medians_and_exclude_verification(m_records):
    report = _report(m_records)
    assert all(report["replay_status"][arm] == {"stable": 1} for arm in cli.M_ARMS)
    for row in m_records["replays"]:
        assert row["deployment_time_sec"] == pytest.approx(
            row["preprocess_time_sec"] + row["setup_time_sec"] + row["solve_time_sec"])
        assert row["verify_time_sec"] == pytest.approx(0.004)
    medians = {arm: statistics.median(row["deployment_time_sec"] for row in m_records["replays"]
                                     if row["arm"] == arm and not row["warmup"])
               for arm in cli.M_ARMS}
    timing = report["by_rhs_count"]["2"]["contrasts"]["restricted_atsolver_vs_model_based"]["replay_timing"]["deployment_time_sec"]
    assert timing["paired_runs"] == timing["paired_matrices"] == 1
    assert timing["geometric_mean_matrix_median_ratio"] == pytest.approx(medians[cli.M_ARMS[0]] / medians[cli.M_ARMS[1]])


def test_one_missing_measured_replay_stays_pending_without_false_failure(m_records):
    partial = [row for row in m_records["replays"] if not (row["arm"] == "model_based" and row["repeat_index"] == 5)]
    report = _report(m_records, partial)
    assert report["replay_status"]["model_based"] == {"pending": 1}
    group = report["by_rhs_count"]["2"]
    assert group["arms"]["model_based"]["rejected_runs"] == 0
    assert group["contrasts"]["restricted_atsolver_vs_model_based"]["replay_timing"]["deployment_time_sec"]["paired_runs"] == 0


@pytest.mark.parametrize("bad", ["duplicate", "unassigned", "source", "ledger", "phase", "replay_duplicate", "selected_summary"])
def test_bound_m_results_reject_malformed_duplicate_or_unassigned_records(m_records, bad):
    records = deepcopy(m_records)
    if bad == "duplicate":
        records["rows"].append(deepcopy(records["rows"][0]))
    elif bad == "unassigned":
        records["rows"][0]["repetition"] = 1
    elif bad == "source":
        records["rows"][0]["source_snapshot_sha256"] = "f" * 64
    elif bad == "ledger":
        records["rows"][0]["search"]["result"]["run"]["proposals"][0]["terminal_outcome"] = "duplicate"
    elif bad == "phase":
        records["replays"][0]["solve_time_sec"] += 1.0
    elif bad == "selected_summary":
        records["rows"][0]["search"]["result"]["cost_summary"]["online_selected_deployment_time_sec"] += 1.0
    else:
        records["replays"].append(deepcopy(records["replays"][0]))
    with pytest.raises(ValueError):
        _report(records)


def test_different_k_is_not_pooled_with_observed_k(m_records):
    records = deepcopy(m_records)
    other = m_workload(32).model_copy(update={"workload_id": "unrun-K32"})
    records["manifest"]["workloads"].append(other.model_dump(mode="json"))
    report = _report(records)
    assert report["expected_tasks"] == 4 and report["completed_tasks"] == 2
    assert report["by_rhs_count"]["2"]["matrix_count"] == 1
    assert report["by_rhs_count"]["32"]["matrix_count"] == 1
    for arm in report["by_rhs_count"]["32"]["arms"].values():
        assert arm["unknown_runs"] == 1
        assert arm["acceptance_rate"] is None


@pytest.fixture
def s_records(native_m_loop):
    """Exercise the parameter audit on the real runtime with a fake numerical worker."""
    from agentic_solver.formal_protocol.rebuttal_smac import SharedParameterDomain

    run, _ = native_m_loop
    data = m_workload().model_dump(mode="json")
    data["contract"].update(regime="S", rhs_count=1, proposal_budget=6,
                            trusted_execution_budget=6, allow_direct=False,
                            available_backends=["hypre_native_session"])
    data["rhs_seeds"] = [0]
    workload = FormalWorkload.model_validate(data)
    card, _, _, _, audit = cli.prepare_input(
        {"study_kind": "s-parameters", "horizon": 6}, workload, evidence=False)
    domain = SharedParameterDomain.from_card(card)
    assert audit["parameter_domain"] == domain.spec()
    template = domain.templates["gmres_none"]
    proposals = []
    for slot in range(6):
        proposal = template.model_copy(deep=True)
        proposal.action.configuration["solver"]["max_iter"] += slot
        proposals.append(proposal.model_dump_json())
    manifest = {
        "schema_version": cli.SCHEMA, "study_kind": "s-parameters", "run_kind": "smoke",
        "protocol_sha256": "a" * 64, "source_snapshot_sha256": "b" * 64,
        "arms": cli.S_ARMS, "repetitions": [0], "order_seed": 20261108,
        "workloads": [workload.model_dump(mode="json")],
        "input_audits": {workload.workload_id: audit},
        "definitions": {"search": "input plus isolated search", "priors": "offline fixture"},
    }
    arm = "smac_parameters"
    tid = cli.base.task_id(workload.workload_id, 0, arm)
    result = run(workload, FinalizingProposer(proposals))
    isolated = _isolated(result, arm=arm, run_id=tid)
    row = dict(cli.base.common_row(manifest, workload, 0, arm, "smoke"),
               status="completed", search=isolated.model_dump(mode="json"),
               selected_action_sha256=result.accepted_action_sha256,
               input_preparation_time_sec=0.01,
               search_wall_time_sec=0.01 + result.run.physical_cost.workload_wall_time_sec)
    return {"manifest": manifest, "rows": [row], "replays": []}


def test_parameter_analysis_revalidates_all_executed_actions(s_records):
    report = _report(s_records)
    assert report["completed_tasks"] == 1
    assert report["by_rhs_count"]["1"]["arms"]["smac_parameters"]["accepted_runs"] == 1


@pytest.mark.parametrize("corruption", ["missing_domain", "domain_hash", "private_action", "missing_private"])
def test_parameter_analysis_rejects_unbound_or_outside_domain_execution(s_records, corruption):
    data = deepcopy(s_records)
    audit = next(iter(data["manifest"]["input_audits"].values()))
    result = data["rows"][0]["search"]["result"]
    if corruption == "missing_domain":
        del audit["parameter_domain"]
    elif corruption == "domain_hash":
        audit["parameter_domain_sha256"] = "f" * 64
    elif corruption == "private_action":
        result["private_proposals"][0]["proposal"]["action"]["configuration"]["solver"]["max_iter"] = 2001
    else:
        result["private_proposals"] = result["private_proposals"][1:]
    with pytest.raises(ValueError):
        _report(data)

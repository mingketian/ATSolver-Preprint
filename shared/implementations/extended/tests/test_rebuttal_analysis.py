"""Synthetic ledgers only: no provider, matrix loading, or numerical execution."""

from __future__ import annotations

import copy
import json
import math

import pytest

from agentic_solver.formal_protocol.rebuttal_analysis import ARMS, analyze_task01


def _manifest(matrices=2, repetitions=None, kind="formal"):
    return {
        "protocol_sha256": "protocol-new-six-slot",
        "source_snapshot_sha256": "frozen-source",
        "run_kind": kind,
        "workloads": [
            {"workload_id": f"matrix-{index}",
             "provenance_sha256s": [f"matrix-content-{index}"],
             "contract": {"regime": "S"}}
            for index in range(matrices)
        ],
        "repetitions": [0] if repetitions is None else repetitions,
        "arms": list(ARMS),
    }


def _task(manifest, matrix=0, repetition=0, arm="independent", accepted_at=1):
    workload_id = manifest["workloads"][matrix]["workload_id"]
    hashes = [f"action-{workload_id}-{repetition}-{arm}-{q}" for q in range(6)]
    proposals = [
        {"proposal_index": q, "proposed_action_sha256s": [hashes[q]],
         "duplicate": False, "terminal_outcome": "authorized",
         "provider_trace_present": True, "provider_cost_known": True,
         "provider_cost_usd": 0.01, "provider_latency_sec": 0.25,
         "input_tokens": 10, "output_tokens": 3}
        for q in range(6)
    ]
    executions = [
        {"execution_index": q, "source_proposal_index": q,
         "action_sha256": hashes[q], "accepted": accepted_at == q + 1}
        for q in range(6)
    ]
    selected = hashes[accepted_at - 1] if accepted_at is not None else None
    return {
        "workload_id": workload_id, "repetition": repetition, "arm": arm,
        "protocol_sha256": manifest["protocol_sha256"],
        "source_snapshot_sha256": manifest["source_snapshot_sha256"],
        "run_kind": manifest["run_kind"],
        "status": "completed", "selected_action_sha256": selected,
        "search_wall_time_sec": 12.0, "input_preparation_time_sec": 2.0,
        "search": {
            "worker_audit": {"wall_time_sec": 10.0}, "worker_error": None,
            "result": {
                "regime": "S", "satisfied": accepted_at is not None,
                "accepted_action_sha256": selected,
                "cost_summary": {"search_end_to_end_wall_time_sec": 10.0},
                "run": {
                    "protocol_sha256": manifest["protocol_sha256"],
                    "workload_id": workload_id, "arm_id": arm,
                    "proposals": proposals, "executions": executions,
                    "physical_cost": {
                        "provider_pricing_complete": True, "provider_cost_usd": 0.06,
                        "workload_wall_time_sec": 10.0,
                    },
                },
            },
        },
    }


def _replays(task, solve=1.0, preprocess=0.2, setup=0.3, verify=0.01):
    return [
        {key: task[key] for key in (
            "workload_id", "repetition", "arm", "protocol_sha256",
            "source_snapshot_sha256", "run_kind", "selected_action_sha256",
        )} | {
            "repeat_index": index, "warmup": index == 0, "accepted": True,
            "solve_time_sec": 1000.0 if index == 0 else solve,
            "preprocess_time_sec": preprocess, "setup_time_sec": setup,
            "verify_time_sec": verify,
        }
        for index in range(6)
    ]


def _analyze(manifest, tasks=(), replays=(), **kwargs):
    return analyze_task01(
        manifest, list(tasks), list(replays), bootstrap_samples=kwargs.pop("bootstrap_samples", 0),
        **kwargs,
    )


def _find_run(report, arm="independent", repetition=0, workload_id="matrix-0"):
    return next(
        row for row in report["run_records"]
        if (row["workload_id"], row["repetition"], row["arm"])
        == (workload_id, repetition, arm)
    )


def test_full_assignment_has_35_per_arm_and_cumulative_success():
    manifest = _manifest(35)
    tasks = [
        _task(manifest, matrix, 0, arm, accepted_at=3 if matrix < 25 else None)
        for matrix in range(35) for arm in ARMS
    ]
    report = _analyze(manifest, tasks)
    assert report["assigned_runs_per_arm"] == 35
    assert report["expected_task_rows"] == 175
    assert report["search_complete"] is True
    for summary in report["arms"].values():
        assert summary["accepted_runs"] == 25
        assert summary["rejected_runs"] == 10
        assert summary["unknown_runs"] == 0
        assert summary["acceptance_rate"] == pytest.approx(25 / 35)
        assert summary["success_at_proposal"]["2"]["accepted_runs"] == 0
        assert summary["success_at_proposal"]["3"]["accepted_runs"] == 25
        assert summary["success_at_proposal"]["6"]["accepted_runs"] == 25
    json.dumps(report, allow_nan=False)


def test_unrun_and_infrastructure_rows_are_not_numerical_failures():
    manifest = _manifest(3)
    accepted = _task(manifest, matrix=0, accepted_at=6)
    infrastructure = _task(manifest, matrix=1)
    infrastructure.update(status="infrastructure_error", search=None, selected_action_sha256=None)
    report = _analyze(manifest, [accepted, infrastructure])
    summary = report["arms"]["independent"]
    assert summary["accepted_runs"] == 1
    assert summary["rejected_runs"] == 0
    assert summary["infrastructure_error_runs"] == 1
    assert summary["missing_runs"] == 1
    assert summary["unknown_runs"] == 2
    assert summary["acceptance_rate"] is None
    assert summary["acceptance_rate_bounds"] == [1 / 3, 1]
    assert summary["success_at_proposal"]["5"]["accepted_runs"] == 0
    assert summary["success_at_proposal"]["6"]["rate"] is None
    absent = report["arms"]["scalar"]
    assert absent["acceptance_rate"] is None
    assert absent["metrics"]["provider_cost_usd"]["total"] is None
    assert absent["metrics"]["provider_cost_usd"]["observed_subtotal"] is None


def test_duplicates_are_proposals_not_executions_and_wall_scopes_are_separate():
    manifest = _manifest(1, [0], "smoke")
    task = _task(manifest, accepted_at=3)
    run = task["search"]["result"]["run"]
    run["proposals"][1].update(duplicate=True, terminal_outcome="duplicate")
    run["proposals"][1]["proposed_action_sha256s"] = run["proposals"][0]["proposed_action_sha256s"]
    del run["executions"][1]
    for index, execution in enumerate(run["executions"]):
        execution["execution_index"] = index
    report = _analyze(manifest, [task])
    summary = report["arms"]["independent"]
    assert summary["success_at_proposal"]["2"]["accepted_runs"] == 0
    assert summary["success_at_proposal"]["3"]["accepted_runs"] == 1
    assert summary["duplicate_proposals"]["rate_on_recorded_proposals"] == pytest.approx(1 / 6)
    assert summary["metrics"]["execution_count"]["total"] == 5
    assert summary["metrics"]["unique_execution_count"]["total"] == 5
    assert summary["metrics"]["search_wall_time_sec"]["median_of_known"] == 12
    assert summary["metrics"]["worker_search_wall_time_sec"]["median_of_known"] == 10
    assert report["smoke_only"] is True


def test_unknown_provider_prices_and_traces_do_not_turn_into_zero():
    manifest = _manifest(1, [0], "smoke")
    task = _task(manifest)
    run = task["search"]["result"]["run"]
    run["physical_cost"].update(provider_pricing_complete=False, provider_cost_usd=0.0)
    for proposal in run["proposals"]:
        proposal.update(provider_cost_known=False, provider_cost_usd=0.0,
                        provider_trace_present=False, input_tokens=0, output_tokens=0)
    report = _analyze(manifest, [task])
    for name in ("provider_cost_usd", "input_tokens", "output_tokens", "provider_latency_sec"):
        assert report["arms"]["independent"]["metrics"][name]["total"] is None
    task = _task(manifest)
    report = _analyze(manifest, [task])
    assert report["arms"]["independent"]["metrics"]["provider_cost_usd"]["total"] == pytest.approx(0.06)


def test_known_zero_price_is_valid_but_worker_wall_is_not_total_wall_fallback():
    manifest = _manifest(1, [0], "smoke")
    task = _task(manifest)
    task.pop("search_wall_time_sec")
    for proposal in task["search"]["result"]["run"]["proposals"]:
        proposal["provider_cost_usd"] = 0.0
    report = _analyze(manifest, [task])
    metrics = report["arms"]["independent"]["metrics"]
    assert metrics["provider_cost_usd"]["total"] == 0.0
    assert metrics["search_wall_time_sec"]["total"] is None
    assert metrics["worker_search_wall_time_sec"]["total"] == 10.0


@pytest.mark.parametrize("reference", ["independent", "structured_neutral"])
def test_full_system_new_contrasts_report_paired_acceptance_and_replay(reference):
    manifest = _manifest(6)
    states = [(True, True), (True, True), (True, False),
              (True, False), (False, True), (False, False)]
    tasks, replays = [], []
    for matrix, (full_ok, reference_ok) in enumerate(states):
        for arm, accepted in (("atsolver_full", full_ok), (reference, reference_ok)):
            task = _task(manifest, matrix, 0, arm, 1 if accepted else None)
            tasks.append(task)
            if accepted:
                solve = (1.0 if matrix == 0 else 1.5) if arm == "atsolver_full" else 2.0
                replays.extend(_replays(task, solve=solve))
    report = _analyze(manifest, tasks, replays, bootstrap_samples=100, seed=7)
    contrast = report["contrasts"][f"atsolver_full_minus_{reference}"]
    assert contrast["four_cells"] == {
        "both_accepted": 2, "a_only": 2, "b_only": 1, "neither_accepted": 1,
    }
    assert contrast["known_pairs"] == 6
    assert contrast["unknown_pairs"] == 0
    assert contrast["assigned_population_delta_pp"] == pytest.approx(100 / 6)
    assert contrast["complete_case_delta_pp_ci"]["matrix_clusters"] == 6
    timing = contrast["replay_timing"]["solve_time_sec"]["primary"]
    assert timing["paired_matrices"] == timing["paired_runs"] == 2
    assert timing["geometric_mean_matrix_median_ratio"] == pytest.approx(math.sqrt(0.5 * 0.75))
    deployment = contrast["replay_timing"]["deployment_time_sec"]["primary"]
    assert deployment["geometric_mean_matrix_median_ratio"] == pytest.approx(math.sqrt(0.6 * 0.8))
    assert report["recorded_task_rows"] == 12
    assert report["expected_task_rows"] == 6 * len(ARMS)


def test_paired_four_cells_unknowns_and_sharp_assignment_bounds():
    manifest = _manifest(6)
    states = [(True, True), (True, False), (False, True), (False, False), (True, None)]
    tasks = []
    for index, (a, b) in enumerate(states):
        tasks.append(_task(manifest, index, 0, "tried_list", 1 if a else None))
        if b is not None:
            tasks.append(_task(manifest, index, 0, "independent", 1 if b else None))
    report = _analyze(manifest, tasks, bootstrap_samples=100, seed=7)
    contrast = report["contrasts"]["tried_list_minus_independent"]
    assert contrast["four_cells"] == {
        "both_accepted": 1, "a_only": 1, "b_only": 1, "neither_accepted": 1,
    }
    assert contrast["known_pairs"] == 4
    assert contrast["unknown_pairs"] == 2
    assert contrast["assigned_population_delta_pp"] is None
    assert contrast["complete_case_delta_pp"] == 0
    # Fifth pair has a known success (+0..+1); sixth has two unknown outcomes (-1..+1).
    assert contrast["assigned_population_delta_pp_bounds"] == pytest.approx([-100 / 6, 200 / 6])
    assert contrast["complete_case_delta_pp_ci"]["matrix_clusters"] == 4
    assert contrast["complete_case_delta_pp_ci"]["population"] == "known_outcome_pairs_only"
    assert "p_value" not in contrast


def test_bootstrap_reproducible_and_uses_paired_matrices():
    manifest = _manifest(2)
    tasks = [
        _task(manifest, matrix, 0, arm, 1 if arm == "tried_list" and matrix == 0 else None)
        for matrix in range(2) for arm in ("tried_list", "independent")
    ]
    first = _analyze(manifest, tasks, bootstrap_samples=200, seed=11)
    second = _analyze(manifest, tasks, bootstrap_samples=200, seed=11)
    assert first == second
    contrast = first["contrasts"]["tried_list_minus_independent"]
    assert contrast["assigned_population_delta_pp"] == 50
    assert contrast["complete_case_delta_pp_ci"]["matrix_clusters"] == 2
    assert contrast["complete_case_delta_pp_ci"]["lower"] == 0
    assert contrast["complete_case_delta_pp_ci"]["upper"] == 100


def test_replay_warmup_excluded_and_deployment_is_median_of_sums():
    manifest = _manifest(1, [0], "smoke")
    task = _task(manifest)
    replays = _replays(task, solve=1.0, verify=900.0)
    # medians: preprocess=1, setup=1; sum of medians=3, median sum=101.
    for index, row in enumerate(replays[1:]):
        row["preprocess_time_sec"] = [0, 0, 1, 100, 100][index]
        row["setup_time_sec"] = [100, 100, 1, 0, 0][index]
    report = _analyze(manifest, [task], replays)
    replay = _find_run(report)["replay"]
    assert replay["status"] == "stable"
    assert replay["medians"]["solve_time_sec"] == 1
    assert replay["medians"]["deployment_time_sec"] == 101
    assert replay["medians"]["verify_time_sec"] == 900


@pytest.mark.parametrize("modification, expected", [
    ("partial", "pending"), ("missing_warmup", "pending"),
    ("failed_warmup", "replay_rejected"), ("failed_measured", "replay_rejected"),
    ("missing_timing", "timing_incomplete"), ("zero_solve", "nonpositive_timing"),
])
def test_partial_or_failed_replays_never_enter_speed_summary(modification, expected):
    manifest = _manifest(1, [0], "smoke")
    task = _task(manifest)
    replays = _replays(task)
    if modification == "partial":
        replays.pop()
    elif modification == "missing_warmup":
        replays.pop(0)
    elif modification == "failed_warmup":
        replays[0]["accepted"] = False
    elif modification == "failed_measured":
        replays[-1]["accepted"] = False
    elif modification == "missing_timing":
        replays[-1]["solve_time_sec"] = None
    elif modification == "zero_solve":
        for row in replays:
            row["solve_time_sec"] = 0
    report = _analyze(manifest, [task], replays)
    assert _find_run(report)["replay"]["status"] == expected
    assert report["arms"]["independent"]["accepted_runs"] == 1
    timing = report["contrasts"]["tried_list_minus_independent"]["replay_timing"]["solve_time_sec"]
    assert timing["primary"]["geometric_mean_matrix_median_ratio"] is None


def test_primary_uses_single_paired_ratio_then_matrix_geomean():
    manifest = _manifest(7)
    tasks, replays = [], []
    paired = [(1.0, 1.0), (10.0, 100.0), (100.0, 10.0),
              (0.5, 1.0), (1.0, 2.0), (1.5, 3.0), (0.25, 1.0)]
    for matrix, (a, b) in enumerate(paired):
        for arm, value in (("tried_list", a), ("independent", b)):
            task = _task(manifest, matrix, 0, arm)
            tasks.append(task)
            repeats = _replays(task, solve=value)
            if matrix == 6 and arm == "tried_list":
                repeats.pop()  # Incomplete numerical replay excludes this matrix.
            replays.extend(repeats)
    report = _analyze(manifest, tasks, replays, bootstrap_samples=50, seed=1)
    timing = report["contrasts"]["tried_list_minus_independent"]["replay_timing"]["solve_time_sec"]
    assert timing["primary"]["paired_matrices"] == 6
    assert timing["primary"]["paired_runs"] == 6
    assert timing["primary"]["geometric_mean_matrix_median_ratio"] == pytest.approx(math.sqrt(0.5))
    assert timing["primary"]["matrix_ratios"][0]["paired_run_ratios"] == [1.0]
    assert timing["sensitivity"]["paired_matrices"] == 6
    assert timing["sensitivity"]["paired_runs"] == 6
    assert timing["sensitivity"]["geometric_mean_matrix_median_ratio"] == pytest.approx(math.sqrt(0.5))
    ci = timing["primary"]["ratio_ci"]
    reduction_ci = timing["primary"]["reduction_percent_ci"]
    assert reduction_ci["lower"] == pytest.approx(100 * (1 - ci["upper"]))
    assert reduction_ci["upper"] == pytest.approx(100 * (1 - ci["lower"]))


@pytest.mark.parametrize("field", ["protocol_sha256", "source_snapshot_sha256", "selected_action_sha256"])
def test_replay_cannot_cross_protocol_source_or_selected_action(field):
    manifest = _manifest()
    task = _task(manifest)
    replays = _replays(task)
    replays[0][field] = "other-binding"
    with pytest.raises(ValueError):
        _analyze(manifest, [task], replays)


@pytest.mark.parametrize("field", ["protocol_sha256", "source_snapshot_sha256", "selected_action_sha256", "run_kind"])
def test_task_binding_mismatch_rejected(field):
    manifest = _manifest()
    task = _task(manifest)
    task[field] = "other-binding"
    with pytest.raises(ValueError):
        _analyze(manifest, [task])


def test_duplicate_unassigned_or_mixed_inner_rows_rejected():
    manifest = _manifest()
    task = _task(manifest)
    with pytest.raises(ValueError, match="duplicate task"):
        _analyze(manifest, [task, copy.deepcopy(task)])
    unknown = copy.deepcopy(task)
    unknown["workload_id"] = "unassigned"
    with pytest.raises(ValueError, match="outside manifest"):
        _analyze(manifest, [unknown])
    altered = copy.deepcopy(task)
    altered["search"]["result"]["run"]["protocol_sha256"] = "old-E1"
    with pytest.raises(ValueError, match="inner run"):
        _analyze(manifest, [altered])
    replays = _replays(task)
    with pytest.raises(ValueError, match="duplicate replay"):
        _analyze(manifest, [task], replays + [copy.deepcopy(replays[-1])])


def test_contradictory_search_acceptance_and_wrong_proposal_index_rejected():
    manifest = _manifest()
    task = _task(manifest)
    task["search"]["result"]["satisfied"] = False
    with pytest.raises(ValueError, match="contradicts"):
        _analyze(manifest, [task])
    task = _task(manifest)
    task["search"]["result"]["run"]["executions"][0]["source_proposal_index"] = 6
    with pytest.raises(ValueError, match="nonexistent proposal"):
        _analyze(manifest, [task])


def test_replay_on_unsuccessful_or_unknown_search_rejected():
    manifest = _manifest()
    task = _task(manifest)
    with pytest.raises(ValueError, match="bound selected"):
        _analyze(manifest, [], _replays(task))
    rows = _replays(task)
    task["status"] = "infrastructure_error"
    with pytest.raises(ValueError, match="completed bound search"):
        _analyze(manifest, [task], rows)


def test_primary_does_not_use_failed_replay_even_when_search_accepted():
    manifest = _manifest(3)
    tasks, rows = [], []
    for matrix in range(3):
        for arm in ("independent", "tried_list"):
            task = _task(manifest, matrix=matrix, arm=arm)
            tasks.append(task)
            rows.extend(_replays(task, solve=1 if arm == "independent" else 0.5))
    rows[-1]["accepted"] = False
    report = _analyze(manifest, tasks, rows)
    timing = report["contrasts"]["tried_list_minus_independent"]["replay_timing"]["solve_time_sec"]
    assert timing["primary"]["paired_matrices"] == 2
    assert timing["sensitivity"]["paired_runs"] == 2
    assert timing["sensitivity"]["geometric_mean_matrix_median_ratio"] == 0.5
    assert report["arms"]["tried_list"]["accepted_runs"] == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True])
def test_nonfinite_or_invalid_timings_rejected(bad):
    manifest = _manifest()
    task = _task(manifest)
    rows = _replays(task)
    rows[-1]["solve_time_sec"] = bad
    with pytest.raises(ValueError, match="nonnegative"):
        _analyze(manifest, [task], rows)


def test_no_ci_with_one_matrix_and_no_equivalence_or_fake_p_value():
    manifest = _manifest(1)
    tasks = [
        _task(manifest, arm=arm)
        for arm in ("tried_list", "independent")
    ]
    report = _analyze(manifest, tasks, bootstrap_samples=10)
    contrast = report["contrasts"]["tried_list_minus_independent"]
    assert contrast["assigned_population_delta_pp"] == 0
    assert contrast["complete_case_delta_pp_ci"]["lower"] is None
    assert contrast["complete_case_delta_pp_ci"]["status"] == "insufficient_matrix_clusters"
    assert "equivalence claim" in report["definitions"]["intervals"]
    assert "p_value" not in json.dumps(report)


def test_manifest_requires_provenance_and_single_matrix_regime():
    manifest = _manifest()
    for workload in manifest["workloads"]:
        workload["case_specs"] = [{"params": {"file_sha256": "same-matrix-file"}}]
    with pytest.raises(ValueError, match="independent clusters"):
        _analyze(manifest)
    manifest = _manifest()
    manifest["workloads"][0]["contract"]["regime"] = "M"
    with pytest.raises(ValueError, match="regime-S"):
        _analyze(manifest)
    manifest = _manifest()
    del manifest["source_snapshot_sha256"]
    with pytest.raises(ValueError, match="source_snapshot_sha256"):
        _analyze(manifest)


def test_matrix_bootstrap_does_not_claim_family_independence():
    manifest = _manifest(3)
    for workload in manifest["workloads"][:2]:
        workload["case_specs"] = [{"params": {"metadata": {"family": "mfem/poisson3d"}}}]
    report = _analyze(manifest)
    family = report["family_dependence"]
    assert family["known_family_count"] == 1
    assert family["matrix_counts_per_family"] == {"mfem/poisson3d": 2}
    assert family["matrices_without_declared_family"] == 1
    assert family["family_cluster_sensitivity_performed"] is False


def test_formal_single_model_repetition_has_35_per_arm_not_105():
    manifest = _manifest(35, [0])
    tasks = [
        _task(
            manifest, matrix, 0, arm,
            accepted_at=2 if matrix < (27 if arm == "tried_list" else 25) else None,
        )
        for matrix in range(35) for arm in ARMS
    ]
    report = _analyze(manifest, tasks)
    assert report["run_kind"] == "formal"
    assert report["smoke_only"] is False
    assert report["matrix_count"] == 35
    assert report["model_repetitions_per_workload"] == 1
    assert report["repetitions"] == [0]
    assert report["assigned_runs_per_arm"] == 35
    assert report["expected_task_rows"] == report["recorded_task_rows"] == 175
    assert report["search_complete"] is True
    baseline = report["arms"]["independent"]
    assert baseline["accepted_runs"] == 25
    assert baseline["rejected_runs"] == 10
    assert baseline["unknown_runs"] == 0
    assert baseline["acceptance_rate"] == pytest.approx(25 / 35)
    assert baseline["success_at_proposal"]["1"]["accepted_runs"] == 0
    assert baseline["success_at_proposal"]["2"]["accepted_runs"] == 25
    assert baseline["success_at_proposal"]["6"]["denominator"] == 35
    contrast = report["contrasts"]["tried_list_minus_independent"]
    assert contrast["assigned_pairs"] == contrast["known_pairs"] == 35
    assert contrast["four_cells"] == {
        "both_accepted": 25, "a_only": 2, "b_only": 0, "neither_accepted": 8,
    }
    assert contrast["assigned_population_delta_pp"] == pytest.approx(200 / 35)
    json.dumps(report, allow_nan=False)


def test_formal_single_repetition_primary_timing_needs_only_planned_pair():
    manifest = _manifest(3, [0])
    tasks, replays = [], []
    for matrix, ratio in enumerate((0.5, 2.0, 0.25)):
        for arm in ("tried_list", "independent"):
            task = _task(manifest, matrix, 0, arm)
            tasks.append(task)
            repeats = _replays(task, solve=ratio if arm == "tried_list" else 1.0)
            if matrix == 2 and arm == "tried_list":
                repeats.pop()  # Incomplete retiming, not another model repetition.
            replays.extend(repeats)
    report = _analyze(manifest, tasks, replays, bootstrap_samples=50, seed=3)
    assert report["arms"]["tried_list"]["accepted_runs"] == 3
    timing = report["contrasts"]["tried_list_minus_independent"]["replay_timing"]["solve_time_sec"]
    for population in ("primary", "sensitivity"):
        result = timing[population]
        assert result["planned_repetitions"] == [0]
        assert result["planned_repetitions_per_matrix"] == 1
        assert result["paired_matrices"] == result["paired_runs"] == 2
        assert result["geometric_mean_matrix_median_ratio"] == 1.0
        assert result["ratio_ci"]["matrix_clusters"] == 2
        assert [row["paired_repetitions"] for row in result["matrix_ratios"]] == [[0], [0]]
        assert [row["median_paired_ratio"] for row in result["matrix_ratios"]] == [0.5, 2.0]
    assert "do not estimate between-model-call variability" in report["definitions"]["single_model_repetition"]


def test_single_repetition_plan_keeps_unknowns_and_rejects_extra_task_repetition():
    manifest = _manifest(35, [0])
    report = _analyze(manifest, [_task(manifest)])
    summary = report["arms"]["independent"]
    assert summary["accepted_runs"] == 1
    assert summary["unknown_runs"] == 34
    assert summary["rejected_runs"] == 0
    assert summary["acceptance_rate"] is None
    assert summary["acceptance_rate_bounds"] == [1 / 35, 1]
    with pytest.raises(ValueError, match="outside manifest population"):
        _analyze(manifest, [_task(manifest, repetition=1)])


@pytest.mark.parametrize("repetitions", [
    [], [1], [2], [0, 1], [0, 2], [0, 1, 2], [2, 1, 0], [0, 1, 2, 3], [0, 0],
    [False], [-1], [0.0], "0", None,
])
@pytest.mark.parametrize("kind", ["formal", "smoke"])
def test_all_run_kinds_reject_unplanned_repetition_schemes(repetitions, kind):
    manifest = _manifest(kind=kind)
    manifest["repetitions"] = repetitions
    with pytest.raises(ValueError):
        _analyze(manifest)


@pytest.mark.parametrize("index,warmup", [(6, False), (0, False), (2, True)])
def test_replay_index_and_warmup_roles_are_bound(index, warmup):
    manifest = _manifest()
    task = _task(manifest)
    rows = _replays(task)
    rows[0].update(repeat_index=index, warmup=warmup)
    with pytest.raises(ValueError, match="index/warmup"):
        _analyze(manifest, [task], rows)


def test_completed_search_cannot_hide_provider_failure():
    manifest = _manifest()
    task = _task(manifest)
    task["search"]["result"]["run"]["proposals"][-1]["terminal_outcome"] = "provider_failed"
    with pytest.raises(ValueError, match="infrastructure/provider"):
        _analyze(manifest, [task])


def test_seven_contrasts_include_slot_progress_costs_and_exact_timing_wtl():
    manifest = _manifest(3)
    tasks, replays = [], []
    for matrix, ratio in enumerate((0.99, 1.0, 1.01)):
        for arm in ("independent", "tried_list"):
            task = _task(manifest, matrix=matrix, arm=arm,
                         accepted_at=1 if arm == "tried_list" else 3)
            task["search_wall_time_sec"] = 20 + matrix if arm == "tried_list" else 10 + matrix
            tasks.append(task)
            replays.extend(_replays(task, solve=ratio if arm == "tried_list" else 1))
    report = _analyze(manifest, tasks, replays)
    assert len(report["contrasts"]) == 7
    contrast = report["contrasts"]["tried_list_minus_independent"]
    assert contrast["success_at_proposal"]["1"]["assigned_population_delta_pp"] == 100
    assert contrast["success_at_proposal"]["3"]["assigned_population_delta_pp"] == 0
    costs = contrast["paired_search_metrics"]
    assert costs["search_wall_time_sec"]["mean_paired_difference"] == 10
    assert costs["first_accepted_proposal"]["mean_paired_difference"] == -2
    wtl = contrast["replay_timing"]["solve_time_sec"]["primary"]["wins_ties_losses"]
    assert (wtl["wins"], wtl["ties"], wtl["losses"]) == (1, 1, 1)


def test_cost_contrasts_keep_numerical_failures_and_exclude_unknown_prices():
    manifest = _manifest(2)
    tasks = [_task(manifest, matrix=m, arm=arm, accepted_at=None if m else 1)
             for m in range(2) for arm in ("independent", "tried_list")]
    for task in tasks:
        if task["arm"] == "tried_list":
            task["search_wall_time_sec"] = 15
    tasks[-1]["search"]["result"]["run"]["physical_cost"]["provider_pricing_complete"] = False
    metrics = _analyze(manifest, tasks)["contrasts"]["tried_list_minus_independent"]["paired_search_metrics"]
    assert metrics["search_wall_time_sec"]["known_pairs"] == 2
    assert metrics["search_wall_time_sec"]["mean_paired_difference"] == 3
    assert metrics["first_accepted_proposal"]["known_pairs"] == 1
    assert metrics["provider_cost_usd"]["known_pairs"] == 1

"""Synthetic ledgers only; no providers, native workers, or matrix loading."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from agentic_solver.cli.analyze_rebuttal_costs import main
from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    affine_break_even,
    analyze_bank_reuse,
    analyze_cost_document,
    analyze_rmw,
    audit_e5_donor,
    example_document,
    import_matched,
    import_original_rmw,
    import_historical_archive,
    import_task01,
    prepare_e5_bank_ledger,
    source_file,
)
from test_rebuttal_matched_analysis import m_records, native_m_loop  # noqa: F401; offline fixtures
from test_rebuttal_cli_runtime_review import bound_task  # noqa: F401; mocked runtime, no matrices/API


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("coefficients,status,first,last", [
    ((20, 2, 4, 4), "future_crossover", 8, None),
    ((0, 4, 10, 2), "reverse_crossover", 1, 5),
    ((1, 2, 0, 2), "never_no_greater", None, None),
    ((1, 2, 1, 2), "equal_at_every_count", 1, None),
    ((0, 1, 10, 2), "a_no_greater_at_every_count", 1, None),
    ((0.3, 0.1, 0, 0.2), "future_crossover", 3, None),
    ((0, 5, 1, 1), "never_no_greater", None, None),
])
def test_integer_crossovers_include_reversal_and_equality(coefficients, status, first, last):
    result = affine_break_even(*coefficients)
    assert result["status"] == status
    assert result["no_greater_integer_interval"]["first"] == first
    assert result["no_greater_integer_interval"]["last"] == last


@pytest.mark.parametrize("grid", [[0, 1], [2, 1], [1, 1], [1, True], []])
def test_invalid_count_grids_fail(grid):
    with pytest.raises(ValueError):
        affine_break_even(1, 1, 1, 1, grid)


def test_rmw_four_cells_reconstruct_not_failure_count_times_horizon():
    result = analyze_rmw(example_document()["rmw"])
    assert result["complete"] is True
    assert result["a_mean_sec"] == 6.25
    assert result["b_mean_sec"] == 7.25
    assert result["a_minus_b_sec"] == -1
    cells = result["four_cells"]
    assert cells["both_accepted"]["contribution_to_assigned_mean_difference_sec"] == -0.5
    assert cells["a_only"]["contribution_to_assigned_mean_difference_sec"] == -1.75
    assert cells["b_only"]["contribution_to_assigned_mean_difference_sec"] == 1.25
    assert cells["neither_accepted"]["contribution_to_assigned_mean_difference_sec"] == 0
    assert cells["a_only"]["observed_difference_subtotal_sec"] == 3 - 10


def test_rmw_success_above_horizon_clamped_and_missing_success_not_failure():
    spec = example_document()["rmw"]
    spec["pairs"][0]["a"]["first_acceptance_work_sec"] = 50
    assert analyze_rmw(spec)["records"][0]["a_restricted_sec"] == 10
    spec["pairs"][0]["a"]["first_acceptance_work_sec"] = None
    result = analyze_rmw(spec)
    assert result["complete"] is False
    assert result["a_minus_b_sec"] is None
    assert result["accepted_runs_without_raw_work"] == 1
    assert result["four_cells"]["both_accepted"]["pair_count"] == 1


def test_original_rmw_preserves_explicit_missing_cost_censoring_not_reconstructing_it():
    spec = example_document()["rmw"]
    spec["mode"] = "recorded_original_endpoint"
    for pair in spec["pairs"]:
        for label in ("a", "b"):
            arm = pair[label]
            arm["restricted_work_sec"] = arm["first_acceptance_work_sec"] if arm["accepted"] else 10
    spec["pairs"][0]["a"].update(first_acceptance_work_sec=None, restricted_work_sec=10)
    assert analyze_rmw(spec)["complete"] is True
    spec["pairs"][0]["b"]["restricted_work_sec"] = 8
    with pytest.raises(ValueError, match="contradicts"):
        analyze_rmw(spec)


def test_unknown_rmw_outcome_never_converted_to_numerical_failure():
    spec = example_document()["rmw"]
    spec["pairs"][0]["a"] = {"accepted": None, "first_acceptance_work_sec": None}
    result = analyze_rmw(spec)
    assert result["records"][0]["cell"] == "unknown"
    assert result["a_minus_b_sec"] is None


def test_costs_include_verifier_and_do_not_add_api_latency_twice():
    doc = example_document()
    doc["break_even_pairs"][0]["a"]["provider_latency_sec"] = 1000
    result = analyze_cost_document(doc)
    pair = result["break_even"]["records"][0]
    assert pair["fresh_deployment"]["grid"][0]["a_total_sec"] == 22
    assert pair["fresh_deployment"]["no_greater_integer_interval"]["first"] == 8
    assert pair["persistent_setup"]["grid"][0]["a_total_sec"] == 22
    assert pair["persistent_setup"]["no_greater_integer_interval"]["first"] == 15
    assert result["provenance"]["synthetic_not_research_results"] is True


def test_missing_verification_blocks_full_cost_instead_of_zero_imputation():
    doc = example_document()
    timing = doc["break_even_pairs"][0]["a"]["timing"]
    timing["fresh_verified_deployment_time_sec"] = None
    timing["solve_verify_time_sec"] = None
    pair = analyze_cost_document(doc)["break_even"]["records"][0]
    assert pair["fresh_deployment"] is None
    assert pair["persistent_setup"] is None


def test_failures_preserved_in_coverage_not_in_favorable_break_even_subset():
    doc = example_document()
    failed = copy.deepcopy(doc["break_even_pairs"][0])
    failed["pair_id"] = "failure"
    failed["a"]["outcome"] = "failed"
    doc["break_even_pairs"].append(failed)
    result = analyze_cost_document(doc)["break_even"]
    assert result["assigned_pairs"] == 2
    assert result["outcome_cells"]["b_only"] == 1
    assert result["fresh_status_counts"]["unavailable"] == 1
    assert result["all_assigned_search_costs"]["a"]["cumulative_run_search_wall_sec"]["complete_total"] == 40
    assert result["all_assigned_search_costs"]["a"]["provider_cost_usd"]["complete_total"] is None


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_cost_values_fail_closed(value):
    doc = example_document()
    doc["break_even_pairs"][0]["a"]["search_wall_time_sec"] = value
    with pytest.raises(ValueError):
        analyze_cost_document(doc)


def test_different_search_scope_or_rhs_count_cannot_be_paired():
    doc = example_document()
    doc["break_even_pairs"][0]["a"]["search_scope"] = "worker_only"
    with pytest.raises(ValueError, match="search scopes"):
        analyze_cost_document(doc)
    doc = example_document()
    doc["break_even_pairs"][0]["a"]["timing"]["rhs_count"] = 2
    with pytest.raises(ValueError, match="same RHS count"):
        analyze_cost_document(doc)


def test_retained_state_requires_explicit_evidence_and_no_cross_operator_reuse():
    doc = example_document()
    pair = doc["break_even_pairs"][0]
    pair["persistent_setup"]["retained_after_search"]["a"] = True
    with pytest.raises(ValueError, match="retention_evidence"):
        analyze_cost_document(doc)
    pair["persistent_setup"]["retention_evidence"] = {"a": "explicit synthetic retention ledger"}
    result = analyze_cost_document(doc)["break_even"]["records"][0]
    assert result["persistent_setup"]["grid"][0]["a_total_sec"] == 21
    pair["persistent_setup"]["same_operator"] = False
    with pytest.raises(ValueError, match="same operator"):
        analyze_cost_document(doc)


def test_measured_batches_stay_distinct_from_projection():
    doc = example_document()
    doc["break_even_pairs"][0]["measured_future_batches"] = [
        {"rhs_count": 2, "measurement_scope": "Synthetic complete new batch with verification",
         "a_verified_incremental_sec": 3.5, "b_verified_incremental_sec": 5.0}]
    row = analyze_cost_document(doc)["break_even"]["records"][0]["measured_future_batches"][0]
    assert row["a_total_sec"] == 23.5
    assert row["kind"] == "measured_not_interpolated"


def test_missing_bank_cost_leaves_marginal_available_and_from_zero_unknown():
    bank = example_document()["bank_reuse"]
    result = analyze_bank_reuse(bank)
    row = result["records"][0]
    assert row["wall_time_sec"]["existing_bank_a_no_greater"] is True
    assert row["wall_time_sec"]["from_zero_a_no_greater"] is None
    assert row["provider_cost_usd"]["existing_bank_a_no_greater"] is False


def test_bank_build_charged_once_reversal_and_unknown_target_stops_complete_totals():
    bank = example_document()["bank_reuse"]
    bank["a"]["build_wall_time_sec"] = 2
    bank["targets"].append({"target_id": "second", "a": {"wall_time_sec": 10}, "b": {"wall_time_sec": 1}})
    result = analyze_bank_reuse(bank)
    assert result["records"][1]["wall_time_sec"]["a"]["from_zero_cumulative"] == 15
    cross = result["crossings"]["from_zero_wall_time_sec"]
    assert cross["first_observed_no_greater_count"] == 1
    assert cross["no_greater_through_last_observed_target_from"] is None
    bank["targets"][1]["a"]["wall_time_sec"] = None
    result = analyze_bank_reuse(bank)
    assert result["records"][1]["wall_time_sec"]["a"]["from_zero_cumulative"] is None
    assert result["records"][1]["wall_time_sec"]["a"]["existing_bank_cumulative"]["observed_subtotal"] == 3


def test_source_hash_binding_fails_closed(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("original")
    doc = example_document()
    doc["provenance"] = {"kind": "measured_records", "source_files": [source_file(source)]}
    assert analyze_cost_document(doc)["provenance"]["kind"] == "measured_records"
    source.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        analyze_cost_document(doc)


def _donor_fixture(tmp_path):
    probes = [
        {"workload_id": "donor-1", "split": "donor", "recipe_id": f"recipe-{i}", "arm": f"fixed-{i}",
         "online_accepted": i == 0,
         "online_preprocess_time_sec": 0.1, "online_setup_time_sec": 0.2,
         "online_solve_time_sec": 1.0, "online_verify_time_sec": 0.05,
         "online_action_worker_wall_time_sec": 2.0} for i in range(2)]
    replays = [
        {"workload_id": "donor-1", "split": "donor", "recipe_id": "recipe-0", "arm": "fixed-0",
         "retime_repetition": i, "is_warmup": i == -1, "accepted": True,
         "preprocess_time_sec": 0.1, "setup_time_sec": 0.2,
         "solve_time_sec": 1.0, "verify_time_sec": 0.05,
         "action_worker_wall_time_sec": 2.0} for i in range(-1, 5)]
    p, r = tmp_path / "probes.csv", tmp_path / "replays.csv"
    _csv(p, probes)
    _csv(r, replays)
    return p, r, probes, replays


def test_e5_audit_counts_warmup_failures_and_separate_validation_cost(tmp_path):
    p, r, _, _ = _donor_fixture(tmp_path)
    result = audit_e5_donor(p, r, expected_donors=1, expected_recipes=2)
    assert result["initial_probe_costs"]["execution_count"] == 2
    assert result["archive_validation_replay_costs"]["execution_count"] == 6
    assert result["actual_recorded_numeric_execution_count"] == 8
    assert result["initial_failed_configurations"] == 1
    assert result["archive_recorded_lifecycle_sec"] == pytest.approx(8 * 1.35)
    assert result["complete_bank_build_wall_time_sec"] is None
    assert result["complete_bank_build_provider_cost_usd"] is None


@pytest.mark.parametrize("problem", ["heldout", "duplicate", "missing_replay", "unaccepted_replay", "missing_phase"])
def test_e5_bad_bindings_and_missing_cost_not_zero(tmp_path, problem):
    p, r, probes, replays = _donor_fixture(tmp_path)
    if problem == "heldout":
        probes[0]["split"] = "heldout"
    elif problem == "duplicate":
        probes.append(probes[0])
    elif problem == "missing_replay":
        replays.pop()
    elif problem == "unaccepted_replay":
        replays[0]["recipe_id"] = "recipe-1"
    else:
        probes[1]["online_solve_time_sec"] = ""
    _csv(p, probes)
    _csv(r, replays)
    if problem == "missing_phase":
        result = audit_e5_donor(p, r, expected_donors=1, expected_recipes=2)
        assert result["initial_probe_costs"]["numerical_lifecycle_sec"]["complete_total"] is None
        assert result["archive_recorded_lifecycle_sec"] is None
    else:
        with pytest.raises(ValueError):
            audit_e5_donor(p, r, expected_donors=1, expected_recipes=2)


def _historical_row(arm, accepted, raw, endpoint):
    return {"arm_id": arm, "applicable": True, "workload_id": "matrix-1", "matrix_group_id": "file-hash",
            "provider_repetition_label": 0, "repetition": 0, "analysis_stratum": "same-contract",
            "protocol_sha256": "historical-protocol", "first_acceptance_observed": accepted,
            "trusted_work_to_first_acceptance_sec": raw,
            "restricted_trusted_work_to_first_acceptance_sec": endpoint,
            "restricted_trusted_work_horizon_sec": 180, "infrastructure_failure": False}


def test_historical_csv_original_horizon_and_endpoint_import(tmp_path):
    path = tmp_path / "private.csv"
    _csv(path, [_historical_row("a", True, 2, 2), _historical_row("b", False, "", 180)])
    doc = import_original_rmw([path], arm_a="a", arm_b="b")
    result = analyze_cost_document(doc)["rmw"]
    assert result["horizon_sec"] == 180
    assert result["a_minus_b_sec"] == -178


@pytest.mark.parametrize("problem", ["different_cutoff", "missing_arm", "different_matrix", "anonymous"])
def test_historical_csv_does_not_guess_pairing_or_horizon(tmp_path, problem):
    path = tmp_path / "private.csv"
    rows = [_historical_row("a", True, 2, 2), _historical_row("b", False, "", 180)]
    if problem == "different_cutoff":
        rows[1]["restricted_trusted_work_horizon_sec"] = 60
    elif problem == "missing_arm":
        rows.pop()
    elif problem == "different_matrix":
        rows[1]["matrix_group_id"] = "different-file"
    else:
        for row in rows:
            del row["workload_id"]
    _csv(path, rows)
    with pytest.raises(ValueError):
        import_original_rmw([path], arm_a="a", arm_b="b")


def test_task01_importer_uses_median_of_lifecycle_sums_and_preserves_missing_assignments(tmp_path, monkeypatch):
    from test_rebuttal_analysis import _manifest, _task, _replays

    # This fixture isolates the aggregation arithmetic. Actual inner-ledger
    # source validation is exercised below with the runtime-shaped fixture.
    monkeypatch.setattr("agentic_solver.formal_protocol.rebuttal_cost_analysis._audit_task01_sources", lambda *args: None)

    manifest = _manifest(matrices=1, repetitions=[0])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for arm in ("atsolver_full", "tried_list"):
        task = _task(manifest, arm=arm)
        folder = tmp_path / "tasks" / arm
        folder.mkdir(parents=True)
        (folder / "search.json").write_text(json.dumps(task))
        replays = _replays(task, solve=1, preprocess=0, setup=0, verify=0)
        # Component medians sum to 1; median of paired lifecycle sums is 11.
        for i, replay in enumerate(replays[1:]):
            replay["setup_time_sec"] = 10 if i < 2 else 0
            replay["verify_time_sec"] = 10 if 2 <= i < 4 else 0
        for replay in replays:
            (folder / f"replay-{replay['repeat_index']}.json").write_text(json.dumps(replay))
    doc = import_task01(tmp_path, persistent_rhs_assumption="same single-RHS cost projected")
    timing = doc["break_even_pairs"][0]["a"]["timing"]
    assert timing["fresh_verified_deployment_time_sec"] == 11
    assert "rmw" not in doc
    assert analyze_cost_document(doc)["break_even"]["assigned_pairs"] == 1
    # An assigned but absent arm remains unknown, not a failure or a zero-cost search.
    other = import_task01(tmp_path, arm_b="scalar")
    assert other["break_even_pairs"][0]["b"]["outcome"] == "unknown"


@pytest.mark.parametrize("corrupt", [False, True])
def test_task01_cost_import_validates_inner_replay_not_only_summary(bound_task, corrupt):
    from agentic_solver.cli import run_rebuttal_six_slot as cli
    from test_rebuttal_analysis import _manifest

    task = bound_task
    manifest = _manifest(matrices=1)
    manifest.update(task.plan, workloads=[task.workload.model_dump(mode="json")])
    manifest["workloads"][0]["provenance_sha256s"] = ["e" * 64]
    (task.output / "manifest.json").write_text(json.dumps(manifest))
    task.directory.mkdir(parents=True)
    task.row.update(search_wall_time_sec=10.0, input_preparation_time_sec=1.0)
    (task.directory / "search.json").write_text(json.dumps(task.row))
    metrics = cli._deployment_execution_metrics(task.isolated, task.isolated.result.run.executions)
    metrics["deployment_time_sec"] = sum(metrics[key] for key in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec"))
    for index in range(6):
        row = dict(cli.common_row(manifest, task.workload, 0, task.arm, "formal"), **metrics,
                   selected_action_sha256=task.row["selected_action_sha256"],
                   repeat_index=index, warmup=index == 0, replay=task.isolated.model_dump(mode="json"))
        if corrupt and index == 3:
            row["solve_time_sec"] += 100
        (task.directory / f"replay-{index}.json").write_text(json.dumps(row))
    if corrupt:
        with pytest.raises(ValueError, match="execution ledger"):
            import_task01(task.output)
    else:
        doc = import_task01(task.output)
        assert doc["break_even_pairs"][0]["a"]["timing"]["fresh_verified_deployment_time_sec"] == 1
        assert doc["break_even_pairs"][0]["b"]["outcome"] == "unknown"


def test_cli_example_and_analysis_are_offline_and_refuse_overwrite(tmp_path, capsys):
    input_path, output_path = tmp_path / "fixture.json", tmp_path / "report.json"
    assert main(["example", "--output", str(input_path)]) == 0
    assert main(["analyze", "--input", str(input_path), "--output", str(output_path)]) == 0
    result = json.loads(output_path.read_text())
    assert result["provenance"]["synthetic_not_research_results"] is True
    assert result["rmw"]["a_minus_b_sec"] == -1
    assert result["normalized_input_file"]["sha256"] == source_file(input_path)["sha256"]
    with pytest.raises(FileExistsError):
        main(["example", "--output", str(input_path)])
    assert main(["example"]) == 0
    assert "synthetic_fixture" in capsys.readouterr().out


def _write_matched_records(directory, records):
    (directory / "manifest.json").write_text(json.dumps(records["manifest"]))
    for row in records["rows"]:
        folder = directory / "tasks" / f"{row['workload_id']}-{row['repetition']}-{row['arm']}"
        folder.mkdir(parents=True)
        (folder / "search.json").write_text(json.dumps(row))
    for row in records["replays"]:
        folder = directory / "tasks" / f"{row['workload_id']}-{row['repetition']}-{row['arm']}"
        (folder / f"replay-{row['repeat_index']}.json").write_text(json.dumps(row))


def test_matched_importer_audits_actual_m_schema_and_uses_whole_batch_cost(m_records, tmp_path):
    import statistics

    _write_matched_records(tmp_path, m_records)
    doc = import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based")
    assert "rmw" not in doc
    assert doc["rhs_count"] == 2 and doc["study_kind"] == "m-presets"
    pair = doc["break_even_pairs"][0]
    expected = statistics.median(sum(row[f] for f in (
        "preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec"))
        for row in m_records["replays"] if row["arm"] == "restricted_atsolver" and not row["warmup"])
    assert pair["a"]["timing"]["fresh_verified_deployment_time_sec"] == pytest.approx(expected)
    assert "persistent_setup" not in pair
    report = analyze_cost_document(doc)
    assert report["break_even"]["assigned_pairs"] == 1
    fresh = report["break_even"]["records"][0]["fresh_deployment"]
    assert fresh["rhs_per_deployment"] == 2
    assert "complete 2-RHS batch" in fresh["count_means"]
    assert fresh["grid"][0]["a_total_sec"] == pytest.approx(pair["a"]["search_wall_time_sec"] + expected)


def test_matched_importer_keeps_k_strata_and_unknown_assigned_pairs(m_records, tmp_path):
    from test_rebuttal_matched_runtime import m_workload

    other = m_workload(32).model_copy(update={"workload_id": "unrun-K32"})
    m_records["manifest"]["workloads"].append(other.model_dump(mode="json"))
    _write_matched_records(tmp_path, m_records)
    observed = import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based")
    missing = import_matched(tmp_path, rhs_count=32, arm_a="restricted_atsolver", arm_b="model_based")
    assert len(observed["break_even_pairs"]) == len(missing["break_even_pairs"]) == 1
    assert analyze_cost_document(missing)["break_even"]["outcome_cells"]["unknown"] == 1
    assert analyze_cost_document(missing)["break_even"]["all_assigned_search_costs"]["a"]["cumulative_run_search_wall_sec"]["complete_total"] is None


@pytest.mark.parametrize("bad", ["missing_k", "same_arm", "unassigned_arm", "m_rhs_extrapolation"])
def test_matched_importer_rejects_implicit_or_invalid_comparisons(m_records, tmp_path, bad):
    _write_matched_records(tmp_path, m_records)
    kwargs = {"rhs_count": 2, "arm_a": "restricted_atsolver", "arm_b": "model_based"}
    if bad == "missing_k":
        kwargs["rhs_count"] = 8
    elif bad == "same_arm":
        kwargs["arm_b"] = kwargs["arm_a"]
    elif bad == "unassigned_arm":
        kwargs["arm_b"] = "historical-best-of-6"
    else:
        kwargs["persistent_rhs_assumption"] = "divide batch total by K"
    with pytest.raises(ValueError):
        import_matched(tmp_path, **kwargs)


def test_matched_incomplete_replays_leave_acceptance_but_no_fresh_projection(m_records, tmp_path):
    m_records["replays"] = [row for row in m_records["replays"]
                            if not (row["arm"] == "model_based" and row["repeat_index"] == 5)]
    _write_matched_records(tmp_path, m_records)
    doc = import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based")
    pair = analyze_cost_document(doc)["break_even"]["records"][0]
    assert pair["outcome_cell"] == "both_accepted"
    assert pair["fresh_deployment"] is None


def test_matched_source_ledger_corruption_is_rejected_before_cost_import(m_records, tmp_path):
    m_records["replays"][0]["solve_time_sec"] += 1
    _write_matched_records(tmp_path, m_records)
    with pytest.raises(ValueError):
        import_matched(tmp_path, rhs_count=2, arm_a="restricted_atsolver", arm_b="model_based")


def test_matched_s_explicit_assumption_only_and_rhs_one(tmp_path):
    from test_rebuttal_six_slot_runtime import _workload

    manifest = {
        "schema_version": "atsolver-rebuttal-matched-spaces-v1", "study_kind": "s-parameters",
        "run_kind": "smoke", "protocol_sha256": "a" * 64, "source_snapshot_sha256": "b" * 64,
        "arms": ["atsolver_parameters", "smac_parameters"], "repetitions": [0],
        "workloads": [_workload().model_dump(mode="json")], "order_seed": 1,
        "definitions": {"search": "input preparation plus isolated search", "priors": "offline fixture"},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    kwargs = {"rhs_count": 1, "arm_a": "atsolver_parameters", "arm_b": "smac_parameters"}
    doc = import_matched(tmp_path, **kwargs)
    assert "persistent_setup" not in doc["break_even_pairs"][0]
    doc = import_matched(tmp_path, persistent_rhs_assumption="fixed operator, equal RHS cost projection", **kwargs)
    assert doc["break_even_pairs"][0]["persistent_setup"]["retained_after_search"] == {"a": False, "b": False}
    with pytest.raises(ValueError, match="rhs_count=1"):
        import_matched(tmp_path, **(kwargs | {"rhs_count": 2}))


def test_matched_cli_requires_k_and_explicit_arms(m_records, tmp_path):
    _write_matched_records(tmp_path, m_records)
    with pytest.raises(SystemExit):
        main(["matched", "--run-dir", str(tmp_path)])
    output = tmp_path / "matched-cost.json"
    assert main(["matched", "--run-dir", str(tmp_path), "--rhs-count", "2",
                 "--arm-a", "restricted_atsolver", "--arm-b", "model_based", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["input_context"]["rhs_count"] == 2


def _archive_fixture(tmp_path, experiment="E1"):
    settings, runs, replays = [], [], []
    arms = [("agent", "knowledge"), ("best_of_6", "knowledge")] if experiment == "E1" else [("agent", "knowledge_compatible_probe"), ("agent", "knowledge")]
    for arm, retrieval in arms:
        tid = f"{experiment}--matrix-1--{arm}--G--{retrieval}--standard--r0"
        workload = {"contract": {"contract_id": tid, "rhs_count": 1, "regime": "S", "proposal_budget": 6},
                    "case_specs": [{"case_id": "matrix-1", "params": {"file_sha256": "matrix-hash"}}],
                    "rhs_seeds": [7]}
        setting = {"task_id": tid, "retiming_warmup_repeats": 1, "retiming_measured_repeats": 5,
                   "provider": {"provider": "offline-fixture", "model_id": "same-model"},
                   "optimization_objective": "solve_time", "image_condition": "G"}
        setting.update({"workload": workload} if experiment == "E1" else workload)
        settings.append(setting)
        runs.append({"task_id": tid, "experiment": experiment, "matrix_id": "matrix-1", "arm": arm,
            "condition": "G_" + retrieval, "repetition": 0, "search_complete": True,
            "infrastructure_failure": False, "applicable": True, "search_satisfied": True,
            "selected_action_sha256": "selected-" + retrieval + arm, "campaign_id": "campaign-" + tid,
            "configuration_wall_time_sec": 10, "context_preparation_time_sec": 2,
            "search_wall_time_sec": 8, "provider_latency_sec": 7,
            "provider_modeled_cost_usd": 0.5, "provider_fee_basis": "modeled_not_invoice"})
        for index in range(-1, 5):
            replays.append({"task_id": tid, "workload_id": "matrix-1", "source_repetition": 0,
                "selected_proposal_sha256s": runs[-1]["selected_action_sha256"],
                "selected_strategy_length": 1, "campaign_id": runs[-1]["campaign_id"],
                "retime_repetition": index, "is_warmup": index == -1, "accepted": True, "satisfied": True,
                "preprocess_time_sec": 0, "setup_time_sec": 10 if index in (0, 1) else 0,
                "solve_time_sec": 1, "verify_time_sec": 10 if index in (2, 3) else 0})
    paths = [tmp_path / "runs.jsonl", tmp_path / "replays.jsonl", tmp_path / "settings.jsonl"]
    for path, rows in zip(paths, (runs, replays, settings)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    kwargs = {"experiment": experiment, "arm_a": arms[0][0], "arm_b": arms[1][0],
              "condition_a": "G_" + arms[0][1], "condition_b": "G_" + arms[1][1]}
    return paths, kwargs, runs, replays, settings


@pytest.mark.parametrize("experiment", ["E1", "E5"])
def test_historical_import_real_shapes_keeps_unknown_scope_and_modeled_fees_separate(tmp_path, experiment):
    paths, kwargs, runs, replays, _ = _archive_fixture(tmp_path, experiment)
    if experiment == "E5":
        paths[:2] = [tmp_path / "runs.csv", tmp_path / "replays.csv"]
        _csv(paths[0], runs)
        _csv(paths[1], replays)
    doc = import_historical_archive(*paths, **kwargs)
    pair = doc["break_even_pairs"][0]
    assert pair["a"]["search_wall_time_sec"] is None
    assert pair["a"]["search_scope"] == "unverified_historical_configuration_timer"
    assert pair["a"]["provider_cost_usd"] is None
    assert pair["a"]["timing"]["fresh_verified_deployment_time_sec"] == 11
    report = analyze_cost_document(doc)
    assert report["break_even"]["assigned_pairs"] == 1
    assert report["break_even"]["records"][0]["fresh_deployment"] is None
    assert report["input_context"]["historical_import_audit"]["observed_fields"][0]["provider_modeled_cost_usd"] == 0.5


@pytest.mark.parametrize("scope,expected", [("configuration_includes_input", 10), ("configuration_excludes_input", 12)])
def test_historical_timer_scope_requires_evidence_and_never_adds_api_twice(tmp_path, scope, expected):
    paths, kwargs, _, _, _ = _archive_fixture(tmp_path)
    with pytest.raises(ValueError, match="evidence"):
        import_historical_archive(*paths, **kwargs, search_scope=scope)
    evidence = tmp_path / "scope.txt"
    evidence.write_text("Synthetic timer-scope source for test only")
    doc = import_historical_archive(*paths, **kwargs, search_scope=scope, scope_evidence=evidence)
    assert doc["break_even_pairs"][0]["a"]["search_wall_time_sec"] == expected
    assert analyze_cost_document(doc)["break_even"]["records"][0]["fresh_deployment"]["grid"][0]["a_total_sec"] == expected + 11


@pytest.mark.parametrize("problem", ["matrix", "contract", "model", "objective", "selected", "campaign", "duplicate_replay", "repetition", "missing_assignment", "duplicate_run"])
def test_historical_binding_errors_rejected(tmp_path, problem):
    paths, kwargs, runs, replays, settings = _archive_fixture(tmp_path)
    if problem == "matrix":
        settings[1]["workload"]["case_specs"][0]["params"]["file_sha256"] = "other"
    elif problem == "contract":
        settings[1]["workload"]["contract"]["proposal_budget"] = 3
    elif problem == "model":
        settings[1]["provider"]["model_id"] = "other-model"
    elif problem == "objective":
        settings[1]["optimization_objective"] = "deployment"
    elif problem == "selected":
        replays[0]["selected_proposal_sha256s"] = "other"
    elif problem == "campaign":
        replays[0]["campaign_id"] = "other"
    elif problem == "duplicate_replay":
        replays.append(replays[0])
    elif problem == "repetition":
        replays[0]["source_repetition"] = 9
    elif problem == "missing_assignment":
        settings.pop()
    else:
        runs.append(runs[0])
    for path, rows in zip(paths, (runs, replays, settings)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        import_historical_archive(*paths, **kwargs)


@pytest.mark.parametrize("problem", ["missing_run", "missing_replay", "failed_replay", "missing_phase", "infrastructure"])
def test_historical_missingness_stays_in_denominator(tmp_path, problem):
    paths, kwargs, runs, replays, settings = _archive_fixture(tmp_path)
    if problem == "missing_run":
        runs.pop(0)
        replays = replays[6:]
    elif problem == "missing_replay":
        replays.pop(1)
    elif problem == "failed_replay":
        replays[1]["accepted"] = False
    elif problem == "missing_phase":
        replays[1]["verify_time_sec"] = None
    else:
        runs[0]["infrastructure_failure"] = True
    for path, rows in zip(paths, (runs, replays, settings)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    doc = import_historical_archive(*paths, **kwargs)
    assert len(doc["break_even_pairs"]) == 1
    a = doc["break_even_pairs"][0]["a"]
    if problem in {"missing_run", "infrastructure"}:
        assert a["outcome"] == "unknown"
    else:
        assert a["outcome"] == "accepted"
        assert a["timing"]["fresh_verified_deployment_time_sec"] is None


def test_historical_cli_and_bank_template_are_real_target_specific_not_fabricated_costs(tmp_path):
    paths, kwargs, _, _, _ = _archive_fixture(tmp_path, "E5")
    normalized, report, bank = [tmp_path / name for name in ("normalized.json", "report.json", "bank.json")]
    args = ["historical", "--runs", str(paths[0]), "--replays", str(paths[1]), "--settings", str(paths[2]),
            "--normalized-output", str(normalized), "--output", str(report)]
    for key, value in kwargs.items():
        args += ["--" + key.replace("_", "-"), value]
    assert main(args) == 0
    assert main(["e5-bank-template", "--archive-input", str(normalized), "--output", str(bank)]) == 0
    doc = json.loads(bank.read_text())
    assert doc["bank_reuse"]["targets"][0]["target_id"] == "matrix-1::rep0"
    assert doc["bank_reuse"]["a"]["build_wall_time_sec"] is None
    assert doc["bank_reuse"]["targets"][0]["a"]["wall_time_sec"] is None
    with pytest.raises(ValueError, match="target_order_authority"):
        analyze_cost_document(doc)
    doc["bank_reuse"]["target_order_authority"] = "Synthetic illustrative order only"
    result = analyze_cost_document(doc)["bank_reuse"]
    assert result["records"][0]["wall_time_sec"]["from_zero_a_no_greater"] is None
    with pytest.raises(FileExistsError):
        main(["e5-bank-template", "--archive-input", str(normalized), "--output", str(bank)])


def test_bank_preparation_rejects_wrong_study_and_source_drift(tmp_path):
    paths, kwargs, _, _, _ = _archive_fixture(tmp_path)
    path = tmp_path / "archive.json"
    doc = import_historical_archive(*paths, **kwargs)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="historical E5"):
        prepare_e5_bank_ledger(path)
    paths[0].write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare_e5_bank_ledger(path)

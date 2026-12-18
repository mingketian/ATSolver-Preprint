"""Synthetic-only Task 7 aggregation fixtures, explicitly bypassing worker types."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_generalization as cli
from agentic_solver.formal_protocol.rebuttal_generalization_analysis import analyze, _read_replays
from test_rebuttal_analysis import _task, _replays


@pytest.fixture
def retrieval_plan(monkeypatch):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"test_fixture": "a" * 64})
    p = cli.prepare_plan(SimpleNamespace(study="retrieval", provider_config=None))
    p.update(run_kind="smoke", protocol_sha256="synthetic-test-only")
    # This unit test exercises aggregation only, not production worker validation.
    monkeypatch.setattr(cli, "validate_search_row", lambda *args: None)
    def validate(row, expected):
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("synthetic test replay identity mismatch")
    monkeypatch.setattr(cli.base, "validate_replay_row", validate)
    p["input_audits"] = {w["workload_id"]: {
        "knowledge": {"reference_recipe_hashes": {f"recipe-{i}": f"action-{i}" for i in range(6)}},
        "knowledge_experience": {"experience_retrieval": {"empty_retrieval": False}},
    } for w in p["workloads"]}
    return p


def _write_searches(plan, output, *, accepted_at=1, verify_by_arm=None):
    wid = cli.task_order(plan, "smoke")[0][0]["workload_id"]
    subset = dict(plan, workloads=[w for w in plan["workloads"] if w["workload_id"] == wid])
    for arm in plan["arms"]:
        row = _task(subset, arm=arm, accepted_at=accepted_at)
        row["input_audit"] = plan["input_audits"][wid][arm]
        directory = output / "tasks" / cli.base.task_id(wid, 0, arm)
        directory.mkdir(parents=True)
        (directory / "search.json").write_text(json.dumps(row))
        if accepted_at is not None:
            for replay in _replays(
                row, solve=1.04 if arm == "knowledge_experience" else 1.2,
                verify=(verify_by_arm or {}).get(arm, 0.01),
            ):
                (directory / f"replay-{replay['repeat_index']}.json").write_text(json.dumps(replay))
    return wid


def _write_references(plan, output, *, stable=True):
    wid = cli.task_order(plan, "smoke")[0][0]["workload_id"]
    w = cli.FormalWorkload.model_validate(next(w for w in plan["workloads"] if w["workload_id"] == wid))
    for i in range(6):
        name = f"recipe-{i}"
        directory = output / "references" / cli.base.task_id(wid, 0, name)
        directory.mkdir(parents=True)
        row = dict(cli.base.common_row(plan, w, 0, name, plan["run_kind"]), selected_action_sha256=f"action-{i}")
        for replay in _replays(row, solve=1.0 + i):
            replay["accepted"] = stable
            (directory / f"replay-{replay['repeat_index']}.json").write_text(json.dumps(replay))


def test_target_is_distinct_from_acceptance_and_uses_best_stable_reference(retrieval_plan, tmp_path):
    _write_searches(retrieval_plan, tmp_path)
    _write_references(retrieval_plan, tmp_path)
    report = analyze(retrieval_plan, tmp_path)
    assert report["expected_tasks"] == report["completed_tasks"] == 2
    assert report["reference_complete"] is True
    assert report["reference_recorded_runs"] == report["reference_expected_runs"] == 36
    assert report["groups"]["knowledge"]["accepted_runs"] == 1
    assert report["groups"]["knowledge_experience"]["accepted_runs"] == 1
    assert report["performance_target"]["knowledge"]["attained"] == 0
    assert report["performance_target"]["knowledge_experience"]["attained"] == 1
    assert report["performance_target"]["knowledge_experience"]["unknown"] == 0
    json.dumps(report, allow_nan=False)


def test_missing_reference_not_treated_as_bad_target(retrieval_plan, tmp_path):
    _write_searches(retrieval_plan, tmp_path)
    report = analyze(retrieval_plan, tmp_path)
    assert report["reference_complete"] is False
    assert report["performance_target"]["knowledge_experience"]["unknown"] == 1
    assert report["reference_recorded_runs"] == 0


def test_all_reference_failures_complete_but_target_unavailable(retrieval_plan, tmp_path):
    _write_searches(retrieval_plan, tmp_path)
    _write_references(retrieval_plan, tmp_path, stable=False)
    report = analyze(retrieval_plan, tmp_path)
    assert report["reference_complete"] is True
    assert report["performance_target"]["knowledge_experience"]["unknown"] == 1
    assert {s["status"] for s in report["reference_results"].values()} == {"no_stable_reference"}


def test_search_rejection_remains_denominator_and_fails_target(retrieval_plan, tmp_path):
    _write_searches(retrieval_plan, tmp_path, accepted_at=None)
    _write_references(retrieval_plan, tmp_path)
    report = analyze(retrieval_plan, tmp_path)
    assert report["groups"]["knowledge"]["rejected_runs"] == 1
    assert report["performance_target"]["knowledge"]["rows"][0]["attained"] is False
    assert report["replay_status"]["knowledge"] == {"search_rejected": 1}


def test_replay_filename_index_must_agree(retrieval_plan, tmp_path):
    wid = _write_searches(retrieval_plan, tmp_path)
    path = tmp_path / "tasks" / cli.base.task_id(wid, 0, "knowledge") / "replay-4.json"
    row = json.loads(path.read_text())
    row["repeat_index"] = 3
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Duplicate, misnamed"):
        analyze(retrieval_plan, tmp_path)


def test_missing_one_reference_measurement_does_not_use_partial_best(retrieval_plan, tmp_path):
    wid = _write_searches(retrieval_plan, tmp_path)
    _write_references(retrieval_plan, tmp_path)
    path = tmp_path / "references" / cli.base.task_id(wid, 0, "recipe-5") / "replay-5.json"
    path.unlink()  # Remove only this test-created temporary fixture.
    report = analyze(retrieval_plan, tmp_path)
    assert report["reference_complete"] is False
    assert report["reference_recorded_runs"] == 35
    assert report["performance_target"]["knowledge"]["unknown"] == 1


def test_reference_action_hash_mismatch_fails(retrieval_plan, tmp_path):
    wid = _write_searches(retrieval_plan, tmp_path)
    _write_references(retrieval_plan, tmp_path)
    path = tmp_path / "references" / cli.base.task_id(wid, 0, "recipe-1") / "replay-1.json"
    row = json.loads(path.read_text())
    row["selected_action_sha256"] = "tampered-action"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="identity"):
        analyze(retrieval_plan, tmp_path)


@pytest.mark.parametrize("verify_a, verify_b", [(0.0, 0.0), (0.0, 0.02), (0.02, 0.0), (0.01, 0.02)])
def test_zero_verification_is_preserved_in_summary_differences(retrieval_plan, tmp_path, verify_a, verify_b):
    _write_searches(retrieval_plan, tmp_path, verify_by_arm={
        "knowledge_experience": verify_a, "knowledge": verify_b,
    })
    _write_references(retrieval_plan, tmp_path)
    report = analyze(retrieval_plan, tmp_path)
    contrast = report["contrasts"][0]
    verification = contrast["replay"]["verify_time_sec"]
    assert verification["primary_measure"] == "paired_difference_sec"
    difference = verification["paired_difference_sec"]
    assert difference["known_pairs"] == 1
    assert difference["mean_paired_difference"] == pytest.approx(verify_a - verify_b)
    assert difference["pairs"][0]["a"] == verify_a
    assert difference["pairs"][0]["b"] == verify_b
    nonpositive = verify_a == 0 or verify_b == 0
    assert verification["excluded_nonpositive_pairs"] == int(nonpositive)
    assert verification["paired_runs"] == int(not nonpositive)
    if nonpositive:
        assert verification["geometric_mean_matrix_median_ratio"] is None
        assert verification["reduction_percent"] is None
        assert verification["nonpositive_timing_pairs"][0]["a"] == verify_a
        assert verification["nonpositive_timing_pairs"][0]["b"] == verify_b
    else:
        assert verification["geometric_mean_matrix_median_ratio"] == pytest.approx(verify_a / verify_b)
    assert contrast["replay"]["solve_time_sec"]["geometric_mean_matrix_median_ratio"] == pytest.approx(1.04 / 1.2)
    assert contrast["replay"]["deployment_time_sec"]["geometric_mean_matrix_median_ratio"] == pytest.approx(1.54 / 1.7)
    assert all(status == {"stable": 1} for status in report["replay_status"].values())
    assert report["reference_complete"] is True
    json.dumps(report, allow_nan=False)

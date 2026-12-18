"""Source-bound offline cost adapters; synthetic records, never provider calls."""
import json

import pytest

from agentic_solver.cli import run_rebuttal_generalization as cli
from agentic_solver.cli.analyze_rebuttal_costs import main
from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    analyze_cost_document, import_generalization,
)
from agentic_solver.formal_protocol.rebuttal_generalization_analysis import analyze
from test_rebuttal_generalization_analysis import (  # noqa: F401
    retrieval_plan, _write_searches, _write_references,
)


@pytest.fixture
def cost_run(retrieval_plan, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "validate_plan", lambda *args, **kwargs: None)
    (tmp_path / "manifest.json").write_text(json.dumps(retrieval_plan))
    return retrieval_plan, tmp_path


def _import(path, **kwargs):
    return import_generalization(path, arm_a="knowledge_experience", arm_b="knowledge", **kwargs)


def test_retrieval_costs_use_verified_replay_sum_and_include_preparation_once(cost_run):
    plan, path = cost_run
    _write_searches(plan, path)
    _write_references(plan, path)
    document = _import(path)
    report = analyze_cost_document(document)
    assert report["break_even"]["assigned_pairs"] == 1
    row = report["break_even"]["records"][0]
    assert row["fresh_deployment"]["grid"][0]["a_total_sec"] == pytest.approx(12 + 0.2 + 0.3 + 1.04 + 0.01)
    assert row["persistent_setup"] is None
    assert report["input_context"]["evaluation_cost_scope"]["reference_recipe_records"] == 36
    assert report["input_context"]["evaluation_cost_scope"]["selected_configuration_replay_records"] == 12
    work = report["input_context"]["evaluation_cost_scope"]["selected_configuration_replay_work"]
    assert work["warmup_executions"] == 2
    assert work["recorded_numerical_lifecycle_sec"]["complete_total"] > 2000  # Warmups stay charged in research cost.
    assert len(document["provenance"]["source_files"]) == 51
    assert "rmw" not in report and "bank_reuse" not in report


def test_retrieval_unrun_and_failed_searches_are_distinct(cost_run):
    plan, path = cost_run
    report = analyze_cost_document(_import(path))["break_even"]
    assert report["outcome_cells"]["unknown"] == 1
    assert report["all_assigned_search_costs"]["a"]["cumulative_run_search_wall_sec"]["complete_total"] is None
    _write_searches(plan, path, accepted_at=None)
    report = analyze_cost_document(_import(path))["break_even"]
    assert report["outcome_cells"]["neither_accepted"] == 1
    assert report["all_assigned_search_costs"]["a"]["cumulative_run_search_wall_sec"]["complete_total"] == 12


def test_retrieval_partial_replay_keeps_acceptance_but_blocks_crossover(cost_run):
    plan, path = cost_run
    wid = _write_searches(plan, path)
    (path / "tasks" / cli.base.task_id(wid, 0, "knowledge_experience") / "replay-5.json").unlink()
    row = analyze_cost_document(_import(path))["break_even"]["records"][0]
    assert row["outcome_cell"] == "both_accepted"
    assert row["fresh_deployment"] is None


def test_retrieval_explicit_projection_and_hash_binding(cost_run):
    plan, path = cost_run
    _write_searches(plan, path)
    doc = _import(path, persistent_rhs_assumption="Constant solve cost is an unmeasured projection")
    row = analyze_cost_document(doc)["break_even"]["records"][0]
    assert row["persistent_setup"]["retained_after_search"] == {"a": False, "b": False}
    (path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        analyze_cost_document(doc)


def test_generalization_cost_cli_and_assigned_arms(cost_run, capsys):
    plan, path = cost_run
    _write_searches(plan, path)
    assert main(["generalization", "--run-dir", str(path), "--arm-a", "knowledge_experience",
                 "--arm-b", "knowledge"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input_context"]["study_kind"] == "generalization_retrieval"
    with pytest.raises(ValueError, match="manifest-assigned"):
        import_generalization(path, arm_a="absent", arm_b="knowledge")


def test_configuration_costs_use_provider_free_smac_and_no_reference_charge(cost_run):
    plan, path = cost_run
    plan["study_kind"] = "configuration"
    plan["arms"] = cli.ARMS["configuration"]
    plan["input_audits"] = {w["workload_id"]: {a: {} for a in plan["arms"]} for w in plan["workloads"]}
    (path / "manifest.json").write_text(json.dumps(plan))
    _write_searches(plan, path)
    doc = import_generalization(path, arm_a="atsolver_parameters", arm_b="smac_parameters")
    report = analyze_cost_document(doc)
    assert report["input_context"]["study_kind"] == "generalization_configuration"
    assert report["break_even"]["records"][0]["search_costs"]["b"]["provider_cost_usd"] == 0
    assert report["input_context"]["evaluation_cost_scope"]["reference_recipe_records"] == 0


@pytest.mark.parametrize("verify_a, verify_b", [(0.0, 0.0), (0.0, 0.02), (0.02, 0.0)])
def test_zero_verification_cost_import_retains_exact_lifecycle_costs(cost_run, verify_a, verify_b):
    plan, path = cost_run
    _write_searches(plan, path, verify_by_arm={
        "knowledge_experience": verify_a, "knowledge": verify_b,
    })
    _write_references(plan, path)
    report = analyze_cost_document(_import(path))
    first = report["break_even"]["records"][0]["fresh_deployment"]["grid"][0]
    assert first["a_total_sec"] == pytest.approx(12 + 0.2 + 0.3 + 1.04 + verify_a)
    assert first["b_total_sec"] == pytest.approx(12 + 0.2 + 0.3 + 1.2 + verify_b)
    assert report["break_even"]["outcome_cells"]["both_accepted"] == 1
    json.dumps(report, allow_nan=False)


def test_all_zero_verification_formal_summary_and_cost_cli_complete(cost_run, capsys):
    plan, path = cost_run
    plan["run_kind"] = "formal"
    (path / "manifest.json").write_text(json.dumps(plan))
    for workload in plan["workloads"]:
        subset = dict(plan, workloads=[workload])
        _write_searches(subset, path, verify_by_arm={"knowledge_experience": 0.0, "knowledge": 0.0})
        _write_references(subset, path)
    summary = analyze(plan, path)
    count = len(plan["workloads"])
    assert summary["completed_tasks"] == summary["expected_tasks"] == 2 * count
    assert summary["reference_complete"] is True
    verification = summary["contrasts"][0]["replay"]["verify_time_sec"]
    assert verification["excluded_nonpositive_pairs"] == count
    assert verification["geometric_mean_matrix_median_ratio"] is None
    assert verification["paired_difference_sec"]["known_pairs"] == count
    assert verification["paired_difference_sec"]["mean_paired_difference"] == 0.0
    assert main(["generalization", "--run-dir", str(path), "--arm-a", "knowledge_experience",
                 "--arm-b", "knowledge"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["break_even"]["assigned_pairs"] == count
    assert report["break_even"]["outcome_cells"]["both_accepted"] == count
    assert all(row["fresh_deployment"] is not None for row in report["break_even"]["records"])


def test_configuration_zero_verification_summary_and_costs_complete(cost_run):
    plan, path = cost_run
    plan["study_kind"] = "configuration"
    plan["arms"] = cli.ARMS["configuration"]
    plan["input_audits"] = {w["workload_id"]: {a: {} for a in plan["arms"]} for w in plan["workloads"]}
    (path / "manifest.json").write_text(json.dumps(plan))
    _write_searches(plan, path, verify_by_arm={arm: 0.0 for arm in plan["arms"]})
    summary = analyze(plan, path)
    assert summary["completed_tasks"] == summary["expected_tasks"] == 3
    for contrast in summary["contrasts"]:
        verification = contrast["replay"]["verify_time_sec"]
        assert verification["excluded_nonpositive_pairs"] == 1
        assert verification["paired_difference_sec"]["mean_paired_difference"] == 0.0
    report = analyze_cost_document(import_generalization(
        path, arm_a="atsolver_parameters", arm_b="smac_parameters",
    ))
    assert report["break_even"]["records"][0]["fresh_deployment"] is not None

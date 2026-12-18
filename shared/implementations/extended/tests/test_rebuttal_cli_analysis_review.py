"""Offline integration of draft manifest construction with the analyzer."""

from types import SimpleNamespace

import pytest

from agentic_solver.cli.run_rebuttal_six_slot import (
    BASE_PLAN, common_row, prepare_plan, run_manifest,
)
from agentic_solver.formal_protocol.rebuttal_analysis import analyze_task01
from agentic_solver.formal_protocol.schemas import FormalWorkload


@pytest.fixture(params=[1])
def draft_plan(request):
    # Only reads the checked-in population and hashes source files. No matrix
    # loading, freeze, native process, network request, or model execution.
    plan = prepare_plan(SimpleNamespace(
        base_plan=BASE_PLAN, provider_config=None,
        action_timeout=120.0, numerical_budget=900.0, repetitions=request.param,
    ))
    plan["protocol_sha256"] = "offline-integration-fixture-not-a-frozen-protocol"
    return plan


def test_cli_formal_manifest_analyzes_unrun_population_without_false_failures(draft_plan, tmp_path):
    manifest = run_manifest(draft_plan, tmp_path / "formal", "formal")
    report = analyze_task01(manifest, [], [], bootstrap_samples=0)
    planned_count = len(draft_plan["repetitions"])
    assert report["assigned_runs_per_arm"] == 35 * planned_count
    assert report["model_repetitions_per_workload"] == planned_count
    assert report["expected_task_rows"] == 175 * planned_count
    assert report["family_dependence"]["known_family_count"] == 32
    assert report["family_dependence"]["matrices_without_declared_family"] == 0
    assert report["arms"]["independent"]["unknown_runs"] == 35 * planned_count
    assert report["arms"]["independent"]["rejected_runs"] == 0
    assert report["arms"]["independent"]["acceptance_rate"] is None
    assert report["smoke_only"] is False


def test_cli_smoke_manifest_and_common_row_bind_to_same_population(draft_plan, tmp_path):
    manifest = run_manifest(draft_plan, tmp_path / "smoke", "smoke")
    workload = FormalWorkload.model_validate(manifest["workloads"][0])
    row = common_row(draft_plan, workload, 0, "independent", "smoke")
    row.update(status="infrastructure_error", search=None, selected_action_sha256=None)
    report = analyze_task01(manifest, [row], [], bootstrap_samples=0)
    assert report["assigned_runs_per_arm"] == 1
    assert report["repetitions"] == [0]
    assert report["smoke_only"] is True
    assert report["arms"]["independent"]["infrastructure_error_runs"] == 1
    assert report["source_bindings"]["source_snapshot_sha256"] == draft_plan["source_snapshot_sha256"]
    row["run_kind"] = "formal"
    with pytest.raises(ValueError, match="smoke and formal"):
        analyze_task01(manifest, [row], [], bootstrap_samples=0)

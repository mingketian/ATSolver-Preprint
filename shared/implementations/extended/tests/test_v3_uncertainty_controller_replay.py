from __future__ import annotations

import json

from agentic_solver.workloads.uncertainty_controller_replay import build_uncertainty_controller_replay


def test_uncertainty_controller_replay_filters_noisy_cost_only_repairs(tmp_path):
    scenario_dir = tmp_path / "scenario"
    repeat_dir = scenario_dir / "repeat_00"
    repeat_dir.mkdir(parents=True)
    rows = [
        _step(
            step=0,
            case_id="bootstrap",
            source="bootstrap_adaptive_repair_budget",
            k=1,
            repair=True,
            score=None,
            reason="bootstrap_no_previous_profile",
        ),
        _step(
            step=1,
            case_id="cost_noise",
            source="same_scope_memory_cost_regressed_then_adaptive_k2_repair",
            k=2,
            repair=True,
            score=0.5,
            reason="cost_regression_without_profile_drift",
            scope_distance=0.0,
            matrix_distance=0.0,
            cost_component=1.0,
        ),
        _step(
            step=2,
            case_id="true_regime_change",
            source="profile_scope_mismatch_then_adaptive_k3_repair",
            k=3,
            repair=True,
            score=1.0,
            reason="high_profile_drift",
            scope_distance=1.0,
            matrix_distance=1.0,
            cost_component=1.0,
        ),
    ]
    (repeat_dir / "sequential_policy_steps.json").write_text(json.dumps(rows), encoding="utf-8")

    uncertainty_rows = [
        {
            "scenario_label": "stress",
            "step_index": 1,
            "case_id": "cost_noise",
            "uncertainty_adjusted_cost_drift": 0.0,
        },
        {
            "scenario_label": "stress",
            "step_index": 2,
            "case_id": "true_regime_change",
            "uncertainty_adjusted_cost_drift": 1.0,
        },
    ]
    uncertainty_path = tmp_path / "uncertainty_step_rows.json"
    uncertainty_path.write_text(json.dumps(uncertainty_rows), encoding="utf-8")

    artifacts = build_uncertainty_controller_replay(
        replay_id="unit_uncertainty_replay",
        scenario_outputs={"stress": scenario_dir},
        uncertainty_step_rows_path=uncertainty_path,
        output_dir=tmp_path / "out",
    )

    step_rows = json.loads((tmp_path / "out" / "uncertainty_controller_replay_step_rows.json").read_text())
    by_case = {row["case_id"]: row for row in step_rows}
    assert by_case["cost_noise"]["original_repair_budget"] == 2
    assert by_case["cost_noise"]["replay_repair_budget"] == 0
    assert by_case["cost_noise"]["decision_changed"] is True
    assert by_case["true_regime_change"]["original_repair_budget"] == 3
    assert by_case["true_regime_change"]["replay_repair_budget"] == 3

    scenario_rows = json.loads((tmp_path / "out" / "uncertainty_controller_replay_scenario_rows.json").read_text())
    assert scenario_rows[0]["changed_count"] == 1
    assert scenario_rows[0]["reduced_budget_count"] == 1
    assert artifacts.step_row_count == 3
    assert (tmp_path / "out" / "uncertainty_controller_replay_plot.png").exists()


def _step(
    *,
    step: int,
    case_id: str,
    source: str,
    k: int,
    repair: bool,
    score: float | None,
    reason: str,
    scope_distance: float | None = None,
    matrix_distance: float | None = None,
    cost_component: float | None = None,
) -> dict:
    return {
        "policy_id": "adaptive_repair_budget_controller",
        "step_index": step,
        "case_id": case_id,
        "selected_source": source,
        "repair_triggered": repair,
        "repair_attempt_budget": k,
        "search_candidate_count": k,
        "profile_drift_score": score,
        "profile_drift_reason": reason,
        "profile_scope_distance": scope_distance,
        "matrix_feature_distance": matrix_distance,
        "profile_cost_drift_component": cost_component,
        "all_rhs_accepted": True,
    }

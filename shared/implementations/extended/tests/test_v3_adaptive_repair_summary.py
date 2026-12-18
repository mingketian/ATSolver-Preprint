from __future__ import annotations

import json

from agentic_solver.workloads.adaptive_repair_summary import build_adaptive_repair_summary


def test_adaptive_repair_summary_extracts_cross_scenario_gaps_and_k_distribution(tmp_path):
    regime = tmp_path / "regime"
    drift = tmp_path / "drift"
    _write_retiming_dir(
        regime,
        adaptive_total=0.5,
        adaptive_accepted=1.0,
        fixed_total=0.2,
        fixed_accepted=0.8,
        scoped_total=4.0,
        oracle_total=0.1,
        budgets=[1, 3, 3],
    )
    _write_retiming_dir(
        drift,
        adaptive_total=0.12,
        adaptive_accepted=1.0,
        fixed_total=0.12,
        fixed_accepted=1.0,
        scoped_total=0.22,
        oracle_total=0.1,
        budgets=[1, 0, 0],
    )

    artifacts = build_adaptive_repair_summary(
        summary_id="unit_adaptive",
        scenario_outputs={"regime": regime, "time_drift": drift},
        output_dir=tmp_path / "summary",
    )

    rows = json.loads((tmp_path / "summary" / "adaptive_repair_controller_summary.json").read_text())
    by_label = {row["scenario_label"]: row for row in rows}

    assert artifacts.row_count == 2
    assert by_label["regime"]["adaptive_accepted_gap_vs_fixed_k1"] == 0.19999999999999996
    assert by_label["regime"]["adaptive_total_gap_vs_scoped_sec"] == -3.5
    assert by_label["regime"]["adaptive_repair_budget_counts"] == {"K=1": 1, "K=3": 2}
    assert by_label["regime"]["adaptive_scope_distance_mean"] == 1.0
    assert by_label["regime"]["adaptive_matrix_feature_distance_mean"] == 0.8
    assert by_label["regime"]["adaptive_cost_drift_component_mean"] == 1.0
    assert by_label["time_drift"]["adaptive_total_gap_vs_fixed_k1_sec"] == 0.0
    assert by_label["time_drift"]["adaptive_repair_budget_counts"] == {"K=0": 2, "K=1": 1}
    assert by_label["time_drift"]["adaptive_scope_distance_mean"] == 0.0
    assert by_label["time_drift"]["adaptive_matrix_feature_distance_mean"] == 0.01
    assert by_label["time_drift"]["adaptive_cost_drift_component_mean"] == 0.0
    assert (tmp_path / "summary" / "adaptive_repair_controller_costs.png").exists()
    assert (tmp_path / "summary" / "adaptive_repair_controller_report.md").exists()


def _write_retiming_dir(
    output_dir,
    *,
    adaptive_total,
    adaptive_accepted,
    fixed_total,
    fixed_accepted,
    scoped_total,
    oracle_total,
    budgets,
):
    output_dir.mkdir()
    stats = [
        _policy("adaptive_repair_budget_controller", adaptive_total, adaptive_accepted),
        _policy("budget_conditioned_scoped_repair", fixed_total, fixed_accepted),
        _policy("scoped_memory_bounded_repair", scoped_total, 1.0),
        _policy("oracle_observed", oracle_total, 1.0),
    ]
    (output_dir / "sequential_retiming_policy_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    repeat_dir = output_dir / "repeat_00"
    repeat_dir.mkdir()
    if 3 in budgets:
        component_rows = [
            (None, None, None),
            (1.0, 0.8, 1.0),
            (1.0, 0.8, 1.0),
        ]
    else:
        component_rows = [
            (None, None, None),
            (0.0, 0.01, 0.0),
            (0.0, 0.01, 0.0),
        ]
    steps = []
    for budget, components in zip(budgets, component_rows, strict=True):
        scope_distance, matrix_distance, cost_component = components
        steps.append(
            {
                "policy_id": "adaptive_repair_budget_controller",
                "repair_attempt_budget": budget,
                "profile_scope_distance": scope_distance,
                "matrix_feature_distance": matrix_distance,
                "profile_cost_drift_component": cost_component,
            }
        )
    (repeat_dir / "sequential_policy_steps.json").write_text(json.dumps(steps), encoding="utf-8")


def _policy(policy_id, total, accepted):
    return {
        "policy_id": policy_id,
        "accepted_rate_mean": accepted,
        "total_with_search_mean_sec": total,
        "total_with_search_ci95_low_sec": total - 0.01,
        "total_with_search_ci95_high_sec": total + 0.01,
        "deployment_mean_sec": total / 2.0,
        "search_overhead_mean_sec": total / 2.0,
    }

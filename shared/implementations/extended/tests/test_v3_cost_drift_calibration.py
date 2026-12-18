from __future__ import annotations

import json

from agentic_solver.workloads.cost_drift_calibration import build_cost_drift_calibration_audit


def test_cost_drift_calibration_audit_compares_raw_and_bounded_signals(tmp_path):
    regime = tmp_path / "regime"
    smooth = tmp_path / "smooth"
    _write_steps(regime, ratios=[100.0, 2.0], chosen=[1.0, 1.0])
    _write_steps(smooth, ratios=[0.95, 1.01], chosen=[0.0, 0.014355292977070054])

    artifacts = build_cost_drift_calibration_audit(
        audit_id="unit_cost_calibration",
        scenario_outputs={"regime": regime, "smooth": smooth},
        stale_cost_multiplier=2.0,
        output_dir=tmp_path / "audit",
    )

    rows = json.loads((tmp_path / "audit" / "cost_drift_calibration_rows.json").read_text())
    by_label = {row["scenario_label"]: row for row in rows}

    assert artifacts.row_count == 2
    assert by_label["regime"]["raw_ratio_max"] == 100.0
    assert by_label["regime"]["bounded_log_mean"] == 1.0
    assert by_label["regime"]["chosen_component_max_abs_gap_vs_bounded_log"] == 0.0
    assert by_label["smooth"]["raw_ratio_mean"] == 0.98
    assert 0.0 < by_label["smooth"]["bounded_log_mean"] < 0.02
    assert (tmp_path / "audit" / "cost_drift_calibration_plot.png").exists()
    assert (tmp_path / "audit" / "cost_drift_calibration_report.md").exists()


def test_cost_drift_calibration_pairs_chosen_component_with_same_step(tmp_path):
    scenario = tmp_path / "scenario"
    _write_steps(scenario, ratios=[2.0, 1.0], chosen=[None, 0.0])

    build_cost_drift_calibration_audit(
        audit_id="unit_cost_calibration_missing_component",
        scenario_outputs={"scenario": scenario},
        stale_cost_multiplier=2.0,
        output_dir=tmp_path / "audit",
    )

    rows = json.loads((tmp_path / "audit" / "cost_drift_calibration_rows.json").read_text())
    assert rows[0]["chosen_component_max_abs_gap_vs_bounded_log"] == 0.0


def _write_steps(output_dir, *, ratios, chosen):
    output_dir.mkdir()
    repeat_dir = output_dir / "repeat_00"
    repeat_dir.mkdir()
    steps = [
        {
            "policy_id": "adaptive_repair_budget_controller",
            "profile_cost_ratio": ratio,
            "profile_cost_drift_component": component,
        }
        for ratio, component in zip(ratios, chosen, strict=True)
    ]
    (repeat_dir / "sequential_policy_steps.json").write_text(json.dumps(steps), encoding="utf-8")

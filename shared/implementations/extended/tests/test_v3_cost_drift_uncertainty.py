from __future__ import annotations

import json

from agentic_solver.workloads.cost_drift_uncertainty import build_cost_drift_uncertainty_audit


def test_cost_drift_uncertainty_audit_uses_lower_confidence_bound(tmp_path):
    stale = tmp_path / "stale"
    noisy = tmp_path / "noisy"
    _write_repeated_steps(stale, ratios_by_repeat=[2.5, 3.0, 3.5])
    _write_repeated_steps(noisy, ratios_by_repeat=[0.95, 1.0, 1.05])

    artifacts = build_cost_drift_uncertainty_audit(
        audit_id="unit_uncertainty",
        scenario_outputs={"noisy": noisy, "stale": stale},
        stale_cost_multiplier=2.0,
        output_dir=tmp_path / "audit",
    )

    scenario_rows = json.loads((tmp_path / "audit" / "cost_drift_uncertainty_scenario_rows.json").read_text())
    by_label = {row["scenario_label"]: row for row in scenario_rows}

    assert artifacts.step_row_count == 2
    assert by_label["stale"]["stale_regression_confident_rate"] == 1.0
    assert by_label["stale"]["mean_uncertainty_adjusted_cost_drift"] > 0.0
    assert by_label["noisy"]["any_regression_confident_rate"] == 0.0
    assert by_label["noisy"]["mean_uncertainty_adjusted_cost_drift"] == 0.0
    assert (tmp_path / "audit" / "cost_drift_uncertainty_plot.png").exists()
    assert (tmp_path / "audit" / "cost_drift_uncertainty_report.md").exists()


def _write_repeated_steps(output_dir, *, ratios_by_repeat):
    output_dir.mkdir()
    for repeat_id, ratio in enumerate(ratios_by_repeat):
        repeat_dir = output_dir / f"repeat_{repeat_id:02d}"
        repeat_dir.mkdir()
        rows = [
            {
                "policy_id": "adaptive_repair_budget_controller",
                "step_index": 1,
                "case_id": "case_1",
                "profile_cost_ratio": ratio,
                "profile_cost_drift_component": 1.0 if ratio >= 2.0 else 0.0,
                "repair_attempt_budget": 2,
                "profile_drift_reason": "mild_cost_drift_same_profile",
            }
        ]
        (repeat_dir / "sequential_policy_steps.json").write_text(json.dumps(rows), encoding="utf-8")

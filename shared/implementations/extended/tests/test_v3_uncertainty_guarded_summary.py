from __future__ import annotations

import json

from agentic_solver.workloads.uncertainty_guarded_summary import build_uncertainty_guarded_summary


def test_uncertainty_guarded_summary_distinguishes_smooth_and_regime_switch(tmp_path):
    smooth_dir = tmp_path / "smooth"
    regime_dir = tmp_path / "regime"
    _write_scenario(
        smooth_dir,
        guarded_total=0.12,
        adaptive_total=0.19,
        fixed_total=0.50,
        budgets=[1, 0, 0],
        reasons=["bootstrap_no_previous_profile", "same_profile_cost_stable", "same_profile_cost_stable"],
    )
    _write_scenario(
        regime_dir,
        guarded_total=0.55,
        adaptive_total=0.55,
        fixed_total=4.0,
        budgets=[1, 3, 3],
        reasons=["bootstrap_no_previous_profile", "high_profile_drift", "high_profile_drift"],
    )

    artifacts = build_uncertainty_guarded_summary(
        summary_id="unit_guarded_summary",
        scenario_outputs={"smooth": smooth_dir, "regime": regime_dir},
        output_dir=tmp_path / "summary",
    )

    rows = json.loads((tmp_path / "summary" / "uncertainty_guarded_summary.json").read_text())
    by_label = {row["scenario_label"]: row for row in rows}
    assert artifacts.row_count == 2
    assert by_label["smooth"]["guarded_total_gap_vs_adaptive_sec"] < 0.0
    assert by_label["smooth"]["guarded_total_gap_vs_budget_conditioned_sec"] < 0.0
    assert by_label["smooth"]["guarded_repair_budget_counts"] == {"K=0": 2, "K=1": 1}
    assert "smooth-memory evidence" in by_label["smooth"]["interpretation"]
    assert by_label["regime"]["guarded_total_gap_vs_adaptive_sec"] == 0.0
    assert by_label["regime"]["guarded_repair_budget_counts"] == {"K=1": 1, "K=3": 2}
    assert "regime-change evidence" in by_label["regime"]["interpretation"]
    assert (tmp_path / "summary" / "uncertainty_guarded_cross_suite.png").exists()


def _write_scenario(
    output_dir,
    *,
    guarded_total: float,
    adaptive_total: float,
    fixed_total: float,
    budgets: list[int],
    reasons: list[str],
) -> None:
    output_dir.mkdir()
    stats = [
        _policy("adaptive_repair_budget_controller", total=adaptive_total, search=0.04, repairs=2.0),
        _policy("budget_conditioned_scoped_repair", total=guarded_total + 0.01, search=0.02, repairs=1.0),
        _policy("uncertainty_guarded_repair_budget_controller", total=guarded_total, search=0.01, repairs=1.0),
        _policy("fixed_default", total=fixed_total, search=0.0, repairs=0.0),
        _policy("oracle_observed", total=0.10, search=0.0, repairs=0.0),
    ]
    (output_dir / "sequential_retiming_policy_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    repeat_dir = output_dir / "repeat_00"
    repeat_dir.mkdir()
    steps = [
        {
            "policy_id": "uncertainty_guarded_repair_budget_controller",
            "repair_attempt_budget": budget,
            "profile_drift_reason": reason,
            "selected_workflow_id": "w",
        }
        for budget, reason in zip(budgets, reasons, strict=True)
    ]
    (repeat_dir / "sequential_policy_steps.json").write_text(json.dumps(steps), encoding="utf-8")


def _policy(policy_id: str, *, total: float, search: float, repairs: float) -> dict:
    return {
        "policy_id": policy_id,
        "accepted_rate_mean": 1.0,
        "total_with_search_mean_sec": total,
        "search_overhead_mean_sec": search,
        "repair_count_mean": repairs,
    }

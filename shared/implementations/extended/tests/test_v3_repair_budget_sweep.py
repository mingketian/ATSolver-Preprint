from __future__ import annotations

import json

from agentic_solver.workloads.repair_budget_sweep import build_repair_budget_sweep


def test_repair_budget_sweep_marks_success_cost_pareto_frontier(tmp_path):
    k1 = tmp_path / "k1"
    k2 = tmp_path / "k2"
    k1.mkdir()
    k2.mkdir()
    _write_policy_stats(k1, accepted=0.8, total=1.0, search=0.5, scoped_total=4.0)
    _write_policy_stats(k2, accepted=1.0, total=3.0, search=2.5, scoped_total=4.0)

    artifacts = build_repair_budget_sweep(
        sweep_id="unit_sweep",
        budget_outputs={1: k1, 2: k2},
        output_dir=tmp_path / "sweep",
    )

    rows = json.loads((tmp_path / "sweep" / "repair_budget_sweep_summary.json").read_text(encoding="utf-8"))
    by_k = {row["repair_attempt_budget"]: row for row in rows}

    assert artifacts.row_count == 2
    assert artifacts.budgets == [1, 2]
    assert by_k[1]["accepted_rate_gap_vs_scoped"] == -0.19999999999999996
    assert by_k[1]["total_gap_vs_scoped_sec"] == -3.0
    assert by_k[1]["pareto_efficient"] is True
    assert by_k[2]["pareto_efficient"] is True
    assert (tmp_path / "sweep" / "repair_budget_sweep_pareto.png").exists()
    assert (tmp_path / "sweep" / "repair_budget_sweep_report.md").exists()


def _write_policy_stats(output_dir, *, accepted, total, search, scoped_total):
    rows = [
        {
            "policy_id": "budget_conditioned_scoped_repair",
            "accepted_rate_mean": accepted,
            "total_with_search_mean_sec": total,
            "total_with_search_ci95_low_sec": total - 0.1,
            "total_with_search_ci95_high_sec": total + 0.1,
            "deployment_mean_sec": total - search,
            "search_overhead_mean_sec": search,
            "repair_count_mean": 2.0,
            "memory_used_count_mean": 1.0,
        },
        {
            "policy_id": "scoped_memory_bounded_repair",
            "accepted_rate_mean": 1.0,
            "total_with_search_mean_sec": scoped_total,
        },
    ]
    (output_dir / "sequential_retiming_policy_stats.json").write_text(json.dumps(rows), encoding="utf-8")

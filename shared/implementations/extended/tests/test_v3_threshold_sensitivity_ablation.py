from __future__ import annotations

import json

from agentic_solver.workloads.threshold_sensitivity_ablation import build_threshold_sensitivity_ablation


def test_threshold_sensitivity_ablation_marks_replay_as_non_runtime(tmp_path):
    default_stats = tmp_path / "default_stats.json"
    sensitive_stats = tmp_path / "sensitive_stats.json"
    default_uncertainty = tmp_path / "default_uncertainty.json"
    sensitive_uncertainty = tmp_path / "sensitive_uncertainty.json"
    default_replay = tmp_path / "default_replay.json"
    sensitive_replay = tmp_path / "sensitive_replay.json"

    default_stats.write_text(json.dumps([_stats(repair=1.0, steps=9.0, search=0.01, total=0.12)]), encoding="utf-8")
    sensitive_stats.write_text(json.dumps([_stats(repair=3.0, steps=9.0, search=0.08, total=0.19)]), encoding="utf-8")
    default_uncertainty.write_text(json.dumps([_uncertainty("time_drift", ratio=0.99, bounded=0.01, adjusted=0.0)]), encoding="utf-8")
    sensitive_uncertainty.write_text(
        json.dumps([_uncertainty("low_threshold_time_drift", ratio=1.004, bounded=0.25, adjusted=0.0)]),
        encoding="utf-8",
    )
    default_replay.write_text(json.dumps([_replay("time_drift", original_k=0.11, replay_k=0.11)]), encoding="utf-8")
    sensitive_replay.write_text(
        json.dumps([_replay("low_threshold_time_drift", original_k=0.48, replay_k=0.11, changed=5, reduced=5)]),
        encoding="utf-8",
    )

    artifacts = build_threshold_sensitivity_ablation(
        ablation_id="unit_threshold_ablation",
        default_policy_stats_path=default_stats,
        default_uncertainty_rows_path=default_uncertainty,
        default_controller_replay_rows_path=default_replay,
        sensitive_policy_stats_path=sensitive_stats,
        sensitive_uncertainty_rows_path=sensitive_uncertainty,
        sensitive_controller_replay_rows_path=sensitive_replay,
        output_dir=tmp_path / "out",
    )

    rows = json.loads((tmp_path / "out" / "threshold_sensitivity_ablation_rows.json").read_text())
    assert len(rows) == 3
    by_id = {row["row_id"]: row for row in rows}
    assert by_id["default_threshold_bounded_log_controller"]["repair_rate"] == 1.0 / 9.0
    assert by_id["sensitive_threshold_bounded_log_controller"]["repair_rate"] == 3.0 / 9.0
    replay = by_id["sensitive_threshold_uncertainty_aware_replay"]
    assert replay["evidence_source"] == "decision_replay_not_runtime"
    assert replay["total_with_search_mean_sec"] is None
    assert replay["changed_count"] == 5
    assert replay["reduced_budget_count"] == 5
    assert artifacts.row_count == 3
    assert (tmp_path / "out" / "threshold_sensitivity_ablation_plot.png").exists()


def test_threshold_sensitivity_ablation_can_include_runtime_guarded_controller(tmp_path):
    default_stats = tmp_path / "default_stats.json"
    sensitive_stats = tmp_path / "sensitive_stats.json"
    guarded_stats = tmp_path / "guarded_stats.json"
    default_uncertainty = tmp_path / "default_uncertainty.json"
    sensitive_uncertainty = tmp_path / "sensitive_uncertainty.json"
    default_replay = tmp_path / "default_replay.json"
    sensitive_replay = tmp_path / "sensitive_replay.json"

    default_stats.write_text(json.dumps([_stats(repair=1.0, steps=9.0, search=0.01, total=0.12)]), encoding="utf-8")
    sensitive_stats.write_text(json.dumps([_stats(repair=3.0, steps=9.0, search=0.08, total=0.19)]), encoding="utf-8")
    guarded_stats.write_text(
        json.dumps(
            [
                _stats(
                    repair=1.0,
                    steps=9.0,
                    search=0.012,
                    total=0.121,
                    policy_id="uncertainty_guarded_repair_budget_controller",
                )
            ]
        ),
        encoding="utf-8",
    )
    default_uncertainty.write_text(json.dumps([_uncertainty("time_drift", ratio=0.99, bounded=0.01, adjusted=0.0)]), encoding="utf-8")
    sensitive_uncertainty.write_text(
        json.dumps([_uncertainty("low_threshold_time_drift", ratio=1.004, bounded=0.25, adjusted=0.0)]),
        encoding="utf-8",
    )
    default_replay.write_text(json.dumps([_replay("time_drift", original_k=0.11, replay_k=0.11)]), encoding="utf-8")
    sensitive_replay.write_text(
        json.dumps([_replay("low_threshold_time_drift", original_k=0.48, replay_k=0.11, changed=5, reduced=5)]),
        encoding="utf-8",
    )

    artifacts = build_threshold_sensitivity_ablation(
        ablation_id="unit_threshold_ablation_runtime",
        default_policy_stats_path=default_stats,
        default_uncertainty_rows_path=default_uncertainty,
        default_controller_replay_rows_path=default_replay,
        sensitive_policy_stats_path=sensitive_stats,
        sensitive_uncertainty_rows_path=sensitive_uncertainty,
        sensitive_controller_replay_rows_path=sensitive_replay,
        runtime_guarded_policy_stats_path=guarded_stats,
        output_dir=tmp_path / "out_runtime",
    )

    rows = json.loads((tmp_path / "out_runtime" / "threshold_sensitivity_ablation_rows.json").read_text())
    by_id = {row["row_id"]: row for row in rows}
    runtime = by_id["sensitive_threshold_uncertainty_guarded_runtime"]
    assert artifacts.row_count == 4
    assert runtime["evidence_source"] == "real_runtime_controller"
    assert runtime["total_with_search_mean_sec"] == 0.121
    assert runtime["search_overhead_mean_sec"] == 0.012
    assert runtime["repair_rate"] == 1.0 / 9.0
    assert runtime["mean_repair_budget"] is None


def _stats(
    *,
    repair: float,
    steps: float,
    search: float,
    total: float,
    policy_id: str = "adaptive_repair_budget_controller",
) -> dict:
    return {
        "policy_id": policy_id,
        "accepted_rate_mean": 1.0,
        "total_with_search_mean_sec": total,
        "search_overhead_mean_sec": search,
        "repair_count_mean": repair,
        "step_count": steps,
    }


def _uncertainty(label: str, *, ratio: float, bounded: float, adjusted: float) -> dict:
    return {
        "scenario_label": label,
        "mean_ratio_mean": ratio,
        "mean_bounded_log": bounded,
        "mean_uncertainty_adjusted_cost_drift": adjusted,
    }


def _replay(label: str, *, original_k: float, replay_k: float, changed: int = 0, reduced: int = 0) -> dict:
    return {
        "scenario_label": label,
        "mean_original_repair_budget": original_k,
        "mean_replay_repair_budget": replay_k,
        "replay_repair_rate": replay_k,
        "changed_count": changed,
        "changed_rate": changed / 27.0 if changed else 0.0,
        "reduced_budget_count": reduced,
        "increased_budget_count": 0,
    }

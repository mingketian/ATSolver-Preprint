"""Tests for V3 simple-case early-exit audit artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.workloads.simple_case_early_exit_audit import build_simple_case_early_exit_audit


def test_simple_case_early_exit_audit_flags_suspicious_case_id(tmp_path: Path) -> None:
    """The audit should expose early-exit on risk-token case IDs as a finding."""
    source = tmp_path / "source"
    repeat = source / "repeat_00"
    repeat.mkdir(parents=True)
    (source / "sequential_retiming_policy_stats.json").write_text(
        json.dumps(
            [
                _policy_stats("simple_case_early_exit_controller", accepted=1.0, total=1.0, search=0.0),
                _policy_stats("cost_aware_repair_depth_controller", accepted=1.0, total=1.2, search=0.2),
                _policy_stats("fixed_default", accepted=1.0, total=1.0, search=0.0),
                _policy_stats("oracle_observed", accepted=1.0, total=0.9, search=0.0),
            ]
        ),
        encoding="utf-8",
    )
    (repeat / "sequential_policy_steps.json").write_text(
        json.dumps(
            [
                {
                    "policy_id": "simple_case_early_exit_controller",
                    "case_id": "audit_badly_scaled_spd_case",
                    "selected_source": "simple_case_default_validated_early_exit",
                    "selected_workflow_id": "scipy_cg_jacobi",
                }
            ]
        ),
        encoding="utf-8",
    )

    artifacts = build_simple_case_early_exit_audit(
        audit_id="unit_audit",
        scenario_outputs={"risky": source},
        output_dir=tmp_path / "audit",
    )

    rows = json.loads(Path(artifacts.summary_json).read_text(encoding="utf-8"))
    assert rows[0]["early_exit_step_count"] == 1
    assert rows[0]["suspicious_early_exit_count"] == 1
    assert rows[0]["suspicious_early_exit_case_ids"] == ["audit_badly_scaled_spd_case"]
    assert "potential false-positive" in rows[0]["interpretation"]
    assert Path(artifacts.plot_svg).exists()


def _policy_stats(policy_id: str, *, accepted: float, total: float, search: float) -> dict:
    return {
        "retiming_id": "unit",
        "policy_id": policy_id,
        "repeat_count": 1,
        "step_count": 1,
        "accepted_rate_mean": accepted,
        "total_with_search_mean_sec": total,
        "search_overhead_mean_sec": search,
        "repair_count_mean": 0.0,
    }

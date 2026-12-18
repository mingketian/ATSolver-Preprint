from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.formal_protocol.legacy_compatibility import (
    LEGACY_FULL_EVAL_KEYS,
    build_v2_unique_inventory,
    legacy_compatible_summary,
    legacy_metric_crosswalk,
)


ROOT = Path(__file__).resolve().parents[1]


def test_v2_unique_inventory_preserves_all_historical_case_identities() -> None:
    inventory = json.loads(
        (ROOT / "configs/legacy_compatibility/v2_unique_167_inventory.json").read_text(
            encoding="utf-8"
        )
    )
    current = build_v2_unique_inventory()

    assert inventory["case_count"] == 167
    assert inventory["unique_case_id_count"] == 167
    assert inventory["historical_identity_match_verified"] is True
    assert len(inventory["cases"]) == 167
    assert inventory["historical_case_specs_sha256"] != inventory["current_case_specs_sha256"]
    assert "provenance" in inventory["numerical_compatibility_note"]
    assert [row["case_id"] for row in inventory["cases"]] == [
        row["case_id"] for row in current["cases"]
    ]
    assert inventory["case_ids_sha256"] == current["case_ids_sha256"]
    assert inventory["current_case_specs_sha256"] == current["current_case_specs_sha256"]


def test_metric_crosswalk_accounts_for_every_historical_metric() -> None:
    crosswalk = legacy_metric_crosswalk()
    entries = crosswalk["entries"]

    assert crosswalk["legacy_metric_count"] == len(LEGACY_FULL_EVAL_KEYS)
    assert crosswalk["all_legacy_metrics_accounted_for"] is True
    assert {row["legacy_metric"] for row in entries} == set(LEGACY_FULL_EVAL_KEYS)
    assert {row["status"] for row in entries} == {"retained", "corrected"}


def test_old_repository_artifact_catalog_accounts_for_every_field() -> None:
    catalog = json.loads(
        (
            ROOT / "configs/legacy_compatibility/legacy_artifact_metric_catalog.json"
        ).read_text(encoding="utf-8")
    )

    assert catalog["legacy_artifact_count"] == 7
    assert catalog["legacy_unique_field_count"] >= 100
    assert catalog["all_legacy_fields_accounted_for"] is True
    assert catalog["unaccounted_field_count"] == 0
    fields = {entry["legacy_field"]: entry for entry in catalog["fields"]}
    assert fields["drop_tol"]["v6_status"] == "preserved_appendix_only"
    assert fields["llm_total_tokens"]["v6_status"] == "retained_or_strictly_redefined"
    assert fields["policy_fallback_count"]["v6_status"] == "retired_or_corrected"


def test_legacy_compatible_summary_separates_success_fail_closed_and_recovery() -> None:
    rows = [
        _row(satisfied=True, first_execution_accepted=True, top1_success=True),
        _row(
            satisfied=True,
            execution_recovery_triggered=True,
            execution_recovery_success=True,
            top3_success=True,
            trusted_execution_count=2,
            accepted_execution_count=1,
        ),
        _row(
            satisfied=False,
            task_correct=True,
            correct_fail_closed=True,
            terminal_outcome="stopped",
            trusted_execution_count=0,
            accepted_execution_count=0,
        ),
    ]

    summary = legacy_compatible_summary(rows)["arm_summaries"]["structured_free_parent"]

    assert summary["case_count"] == 3
    assert summary["success_count"] == 2
    assert summary["task_correct_count"] == 3
    assert summary["correct_fail_closed_count"] == 1
    assert summary["repair_trigger_count"] == 1
    assert summary["repair_success_count"] == 1
    assert summary["llm_fallback_count"] == 0
    assert summary["mean_total_time_sec"] is None
    assert set(LEGACY_FULL_EVAL_KEYS).issubset(summary)


def test_first_recommendation_and_provider_clean_require_the_correct_events() -> None:
    rows = [
        _row(
            first_execution_accepted=True,
            top1_success=False,
            provider_call_count=2,
            proposal_count=2,
        ),
        _row(
            arm_id="fixed_gmres_no_pc",
            provider_call_count=0,
            proposal_count=1,
            provider_names="",
            top1_success=True,
        ),
    ]

    summaries = legacy_compatible_summary(rows)["arm_summaries"]

    assert summaries["structured_free_parent"]["first_recommendation_success_count"] == 0
    assert summaries["structured_free_parent"]["provider_clean_case_count"] == 1
    assert summaries["fixed_gmres_no_pc"]["provider_clean_case_count"] == 0


def _row(**updates):
    row = {
        "arm_id": "structured_free_parent",
        "satisfied": True,
        "task_correct": True,
        "correct_fail_closed": False,
        "first_execution_accepted": False,
        "top1_success": False,
        "top3_success": False,
        "execution_recovery_triggered": False,
        "execution_recovery_success": False,
        "provider_failure_count": 0,
        "provider_call_count": 1,
        "proposal_count": 1,
        "malformed_proposal_count": 0,
        "illegal_proposal_count": 0,
        "trusted_execution_count": 1,
        "accepted_execution_count": 1,
        "provider_latency_sec": 1.0,
        "input_tokens": 100,
        "output_tokens": 20,
        "action_worker_numerical_time_sec": 0.1,
        "workload_wall_time_sec": 1.2,
        "best_verified_execution_time_sec": 0.1,
        "time_to_first_verified_solution_sec": 1.1,
        "selected_action_label": "scipy:gmres+ilu:none:build",
        "first_action_label": "scipy:gmres+ilu:none:build",
        "terminal_outcome": "accepted",
        "provider_names": "minimax",
    }
    row.update(updates)
    return row

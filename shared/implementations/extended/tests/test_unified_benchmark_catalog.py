from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.formal_protocol.manifest import canonical_sha256


def _release_dataset(root: Path) -> dict:
    """Load the frozen source catalog shipped by the code-only release."""

    return json.loads(
        (
            root / "configs/formal_protocol/completion_benchmark_dataset_20260815.json"
        ).read_text(encoding="utf-8")
    )


def test_final_dataset_is_one_complete_deduplicated_s_m_q_benchmark() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = _release_dataset(root)

    assert payload["status"] == "pass"
    assert payload["blockers"] == []
    assert set(payload["regimes"]) == {"S", "M", "Q"}
    summary = payload["summary"]
    assert summary["source_label_count"] == 676
    assert summary["canonical_descriptor_count"] == 628
    assert summary["source_alias_labels_collapsed"] == 48
    assert summary["canonical_numerical_task_count"] == 399
    assert summary["canonical_base_problem_count"] == 289
    assert summary["cross_regime_base_problem_count"] == 10
    assert summary["regime_source_label_counts"] == {"S": 502, "M": 140, "Q": 34}
    assert summary["regime_canonical_descriptor_counts"] == {
        "S": 454,
        "M": 140,
        "Q": 34,
    }
    assert summary["regime_canonical_numerical_task_counts"] == {
        "S": 236,
        "M": 130,
        "Q": 33,
    }
    assert summary["regime_canonical_base_problem_counts"] == {
        "S": 236,
        "M": 30,
        "Q": 33,
    }


def test_final_dataset_preserves_every_source_label_without_panel_storage() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = _release_dataset(root)
    assert {row["source_collection"]: row["source_label_count"] for row in payload["sources"]} == {
        "main113": 113,
        "external64": 64,
        "screening12": 12,
        "paper320": 320,
        "legacy167": 167,
    }
    descriptors = [
        row
        for regime in ("S", "M", "Q")
        for row in payload["regimes"][regime]["canonical_descriptors"]
    ]
    aliases = [alias for row in descriptors for alias in row["source_aliases"]]
    assert len(aliases) == 676
    assert len({alias["source_alias_id"] for alias in aliases}) == 676
    assert all(row["descriptor_payload"]["contract"] for row in descriptors)
    assert all(row["canonical_workload_plan"]["workload"]["contract"] for row in descriptors)
    assert all("panel" not in alias for alias in aliases)
    assert "panel_summary" not in payload
    assert "canonical_descriptors" not in payload


def test_final_dataset_hash_and_hierarchy_are_self_consistent() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = _release_dataset(root)
    observed = payload["dataset_sha256"]
    assert observed == canonical_sha256(
        {key: value for key, value in payload.items() if key != "dataset_sha256"}
    )
    descriptor_ids = {
        row["canonical_id"]
        for regime in ("S", "M", "Q")
        for row in payload["regimes"][regime]["canonical_descriptors"]
    }
    referenced_ids = {
        descriptor_id
        for base in payload["base_problems"]
        for task in base["numerical_tasks"]
        for descriptor_id in task["canonical_descriptor_ids"]
    }
    assert descriptor_ids == referenced_ids

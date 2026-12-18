from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.formal_protocol.benchmark_catalog import build_filtered_benchmark_view
from agentic_solver.formal_protocol.unified_benchmark_plan import verify_unified_benchmark_dataset


ROOT = Path(__file__).resolve().parents[1]


def test_final_filtered_view_has_requested_counts_and_full_exclusion_ledger() -> None:
    source = json.loads(
        (ROOT / "configs/formal_protocol/completion_benchmark_dataset_20260815.json").read_text()
    )
    selection = json.loads(
        (ROOT / "configs/formal_protocol/final_benchmark_selection_450_140_30.json").read_text()
    )
    view = build_filtered_benchmark_view(
        source_dataset=source,
        exclusion_records=selection["exclusions"],
        benchmark_id=selection["benchmark_id"],
        selection_provenance={key: value for key, value in selection.items() if key != "exclusions"},
    )

    assert verify_unified_benchmark_dataset(view)
    assert view["summary"]["regime_canonical_descriptor_counts"] == {
        "S": 450,
        "M": 140,
        "Q": 30,
    }
    retained = {
        row["canonical_id"]
        for regime in ("S", "M", "Q")
        for row in view["regimes"][regime]["canonical_descriptors"]
    }
    assert retained.isdisjoint({row["canonical_id"] for row in selection["exclusions"]})
    assert view["selection_provenance"]["selection_outcome_informed"] is True
    assert view["parent_dataset_sha256"] == source["dataset_sha256"]

from __future__ import annotations

import json
from collections import Counter

from agentic_solver.benchmark.cases import list_suite, materialize_case
from agentic_solver.benchmark.paper320 import audit_paper320_manifest
from agentic_solver.config import get_project_paths
from agentic_solver.formal_protocol.paper320_compatibility import (
    build_paper320_population_candidate,
    build_paper320_compatibility_plan,
)
from agentic_solver.formal_protocol.arm_selection import (
    LEGACY_COMPATIBILITY_RQ1_ARMS,
    LEGACY_COMPATIBILITY_RQ3_M_ARMS,
    LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
)
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan


def test_paper320_source_manifest_and_public_matrix_bytes_are_complete() -> None:
    audit = audit_paper320_manifest()
    suite = list_suite("paper320_workload_contracts")

    assert audit["status"] == "pass"
    assert audit["case_count"] == 320
    assert audit["public_matrix_count"] == 24
    assert all(row["checksum_ok"] for row in audit["public_matrix_checksums"])
    assert len(suite) == 320
    assert len({spec.case_id for spec in suite}) == 320


def test_paper320_each_source_block_materializes_with_current_generators() -> None:
    suite = list_suite("paper320_workload_contracts")
    by_source = {}
    for spec in suite:
        by_source.setdefault(spec.params["metadata"]["source"], spec)

    assert set(by_source) == {
        "paper320:S_synthetic_single_matrix",
        "paper320:S_public_matrix",
        "paper320:M_multi_rhs",
        "paper320:Q_sequence",
        "paper320:R_recovery_stress",
    }
    for spec in by_source.values():
        case = materialize_case(spec)
        assert case.A.shape[0] > 0
        assert case.A.shape[0] == case.A.shape[1]


def test_paper320_current_runtime_adapter_preserves_all_labels_and_executes_real_mq() -> None:
    root = get_project_paths().root
    base_path = (
        root
        / "configs/formal_protocol/final_native_study"
        / "unified_benchmark_450_140_30.template.candidate.json"
    )
    base = FormalCampaignPlan.model_validate(json.loads(base_path.read_text(encoding="utf-8")))
    plan, audit = build_paper320_compatibility_plan(base_plan=base)

    assert audit["status"] == "pass"
    assert plan.rq1_arms == LEGACY_COMPATIBILITY_RQ1_ARMS
    assert plan.evaluation_panel["active_agent_arms"] == {
        "RQ3_M": LEGACY_COMPATIBILITY_RQ3_M_ARMS,
        "RQ3_Q": LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
    }
    assert "fresh_worker_retiming_role" not in plan.evaluation_panel
    assert plan.evaluation_panel["deployment_timing_role"] == (
        "online_selected_candidate_measurement"
    )
    assert len(plan.workloads) == 320
    assert Counter(item.workload.contract.regime for item in plan.workloads) == {
        "S": 256,
        "M": 40,
        "Q": 24,
    }
    assert all(
        item.workload.contract.incumbent_min_absolute_improvement_sec == 0.0
        and item.workload.contract.incumbent_min_relative_improvement == 0.0
        for item in plan.workloads
    )
    m_items = [item for item in plan.workloads if item.workload.contract.regime == "M"]
    assert Counter(item.workload.contract.rhs_count for item in m_items) == {
        4: 10,
        8: 20,
        16: 10,
    }
    assert all(
        len(item.workload.rhs_seeds) == item.workload.contract.rhs_count
        for item in m_items
    )
    q_items = [item for item in plan.workloads if item.workload.contract.regime == "Q"]
    assert all(item.workload.contract.system_count == 6 for item in q_items)
    assert all(len(item.workload.case_specs) == 6 for item in q_items)
    q1 = next(item for item in q_items if item.workload.workload_id.endswith("q1_slow_drift"))
    q2 = next(item for item in q_items if item.workload.workload_id.endswith("q2_regime_switch"))
    q3 = next(item for item in q_items if item.workload.workload_id.endswith("q3_setup_reuse_probe"))
    def numerical_params(item):
        return json.dumps(
            {
                key: value
                for key, value in item.params.items()
                if key not in {"metadata", "paper320_provenance"}
            },
            sort_keys=True,
        )

    assert len({numerical_params(spec) for spec in q1.workload.case_specs}) == 6
    assert len({numerical_params(spec) for spec in q2.workload.case_specs}) == 2
    assert len({numerical_params(spec) for spec in q3.workload.case_specs}) == 1
    assert [
        spec.params["paper320_provenance"]["paper320_sequence_position"]
        for spec in q2.workload.case_specs
    ] == list(range(6))
    assert plan.evaluation_panel["evidence_role"] == "secondary_compatibility_not_main_confirmatory"
    assert "never pool" in plan.evaluation_panel["pooling_rule"]

    population = build_paper320_population_candidate(plan=plan, repo_root=root)
    assert population["status"] == "ready_for_review"
    assert population["source_label_count"] == 320
    assert population["case_count"] == 440
    assert population["split_counts"] == {"formal_evaluation": 440}
    external = population["external_validity_summary"]
    assert external["public_suite_sparse_unique_source_artifact_count"] == 24
    assert external["public_suite_sparse_unique_matrix_count"] == 23
    assert all(row["split"] == "formal_evaluation" for row in population["rows"])

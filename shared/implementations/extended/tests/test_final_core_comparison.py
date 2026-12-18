from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare_final_core_systems.py"
    spec = importlib.util.spec_from_file_location("compare_final_core_systems", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(
    *,
    regime: str,
    workload: str,
    satisfied: bool,
    proposal_budget: int = 4,
    execution_budget: int = 4,
    rhs_compatibility_status: str = "compatible",
    correct_fail_closed: bool = False,
    infrastructure_failure: bool = False,
) -> dict[str, str]:
    value = "true" if satisfied else "false"
    return {
        "research_question": {"S": "RQ1", "M": "RQ3_M", "Q": "RQ3_Q"}[regime],
        "workload_id": workload,
        "contract_id": f"contract::{workload}",
        "repetition": "0",
        "provider_repetition_label": "0",
        "regime": regime,
        "satisfied": value,
        "rhs_compatibility_status": rhs_compatibility_status,
        "correct_fail_closed": "true" if correct_fail_closed else "false",
        "infrastructure_failure": "true" if infrastructure_failure else "false",
        "task_correct": value,
        "best_achieved_coverage": "1.0" if satisfied else "0.0",
        "invalid_proposal_rate": "0.0",
        "provider_failure_count": "0",
        "proposal_count": "1",
        "trusted_execution_count": "1",
        "accepted_execution_count": "1" if satisfied else "0",
        "top1_success": value,
        "execution_recovery_triggered": "false",
        "execution_recovery_success": "false",
        "time_to_first_verified_solution_sec": "1.0" if satisfied else "",
        "best_verified_execution_time_sec": "0.1" if satisfied else "",
        "charged_search_numerical_cost_sec": "0.1",
        "setup_time_sec": "0.01",
        "solve_time_sec": "0.08",
        "input_tokens": "10",
        "output_tokens": "5",
        "provider_latency_sec": "0.5",
        "provider_cost_usd": "0.001",
        "peak_rss_bytes": "1024",
        "seeded_search_protocol_present": "false",
        "seed_contract_satisfied": "false",
        "repair_rescue": "false",
        "provenance_block_id": workload,
        "declared_proposal_budget": str(proposal_budget),
        "declared_trusted_execution_budget": str(execution_budget),
    }


def test_final_core_comparator_requires_exact_matched_units_and_renders_tables() -> None:
    module = _module()
    rows_by_system = {
        system: [
            _row(regime="S", workload="s-1", satisfied=True),
            _row(regime="M", workload="m-1", satisfied=True),
            _row(regime="Q", workload="q-1", satisfied=system != "fixed_default"),
        ]
        for system in module.CORE_SYSTEMS
    }

    units = module._validate_matched_units(rows_by_system)
    summary = module._summary_rows(rows_by_system, failure_penalty_sec=180.0)
    latex = module._render_latex(summary)

    assert len(units) == 3
    assert len(summary) == 21
    assert "Best-of-N + ATSolver" in latex
    assert "\\begin{table*}" in latex


def test_final_core_comparator_keeps_provider_repetitions_distinct(tmp_path: Path) -> None:
    module = _module()
    rows_by_system = {}
    for system in module.CORE_SYSTEMS:
        first = _row(regime="S", workload="s-1", satisfied=True)
        second = _row(regime="S", workload="s-1", satisfied=False)
        second["provider_repetition_label"] = "1"
        rows_by_system[system] = [first, second]

    units = module._validate_matched_units(rows_by_system)
    repetition_rows = module._repetition_summary_rows(
        rows_by_system, failure_penalty_sec=180.0
    )
    mean_std = module._mean_std_rows(repetition_rows)

    assert len(units) == 2
    atsolver = next(
        row
        for row in mean_std
        if row["system_id"] == "atsolver" and row["regime"] == "S"
    )
    assert atsolver["provider_repetition_count"] == 2
    assert atsolver["satisfaction_rate_mean"] == 0.5
    assert atsolver["satisfaction_rate_std"] is not None
    figures = module._write_core_figures(
        output_dir=tmp_path,
        mean_std_rows=mean_std,
    )
    assert set(figures) == {
        "figures/core_quality_by_regime.pdf",
        "figures/core_quality_by_regime.png",
        "figures/core_cost_by_regime.pdf",
        "figures/core_cost_by_regime.png",
    }
    assert all((tmp_path / path).is_file() for path in figures)


def test_final_core_comparator_labels_resource_curve_budget_mismatch() -> None:
    module = _module()
    rows_by_system = {
        system: [
            _row(
                regime="S",
                workload="s-1",
                satisfied=True,
                proposal_budget=8 if system == "expert_guided_best_of_n" else 4,
                execution_budget=8 if system == "expert_guided_best_of_n" else 4,
            )
        ]
        for system in module.CORE_SYSTEMS
    }

    comparisons = module._paired_system_comparisons(
        rows_by_system,
        failure_penalty_sec=180.0,
        bootstrap_samples=100,
        seed=7,
    )
    best_of_n_rows = [
        row
        for row in comparisons
        if row["arm_a"] == "expert_guided_best_of_n"
        and row["contrast_role"] == "resource_curve"
    ]

    assert best_of_n_rows
    assert all(row["contrast_role"] == "resource_curve" for row in best_of_n_rows)
    assert all(row["budget_matched"] is False for row in best_of_n_rows)
    assert all("holm_adjusted_sign_pvalue" in row for row in comparisons)


def test_final_core_comparator_filters_contrasts_for_system_subset() -> None:
    module = _module()
    rows_by_system = {
        system: [_row(regime="S", workload="s-1", satisfied=True)]
        for system in module.CORE_SYSTEMS
        if system != "best_of_n_seeded_atsolver"
    }

    comparisons = module._paired_system_comparisons(
        rows_by_system,
        failure_penalty_sec=180.0,
        bootstrap_samples=100,
        seed=7,
    )

    assert comparisons
    assert all(
        "best_of_n_seeded_atsolver" not in {row["arm_a"], row["arm_b"]}
        for row in comparisons
    )


def test_final_core_inference_collapses_provider_repetitions_to_workload_units() -> None:
    module = _module()
    rows_by_system = {}
    for system in module.CORE_SYSTEMS:
        first = _row(regime="S", workload="s-1", satisfied=True)
        second = {**first, "provider_repetition_label": "1"}
        rows_by_system[system] = [first, second]

    comparisons = module._paired_system_comparisons(
        rows_by_system,
        failure_penalty_sec=180.0,
        bootstrap_samples=100,
        seed=7,
    )

    assert comparisons
    assert all(row["unit_count"] == 1 for row in comparisons)
    assert all(row["repetition_pair_count"] == 2 for row in comparisons)
    assert all(row["inferential_unit"] == "workload" for row in comparisons)


def test_expert_best_of_n_and_atsolver_are_compared_at_a_matched_budget() -> None:
    """Both systems declare the same horizon, so the contrast must be budget-matched.

    Every other pairing that involves ATSolver rides a resource curve, which
    cannot separate feedback from extra budget.
    """
    module = _module()
    rows_by_system = {
        system: [_row(regime="S", workload="s-1", satisfied=True, proposal_budget=3, execution_budget=3)]
        for system in ("expert_guided_best_of_n", "atsolver")
    }
    comparisons = module._paired_system_comparisons(
        rows_by_system, failure_penalty_sec=180.0, bootstrap_samples=100, seed=7
    )
    matched = [row for row in comparisons if row["contrast_role"] == "matched_horizon_search"]
    assert matched, "expert_guided_best_of_n vs atsolver contrast is missing"
    assert {row["arm_a"] for row in matched} == {"expert_guided_best_of_n"}
    assert {row["arm_b"] for row in matched} == {"atsolver"}
    assert all(row["budget_matched"] for row in matched)
    assert all(row["declared_budget_pairs"] for row in matched)


def test_repair_rescue_is_undefined_for_systems_without_a_seed_repair_split() -> None:
    """``repair_rescue`` decomposes a seeded search into seed and repair phases.

    A system that never runs that split has no rescue opportunity to report, so
    the summary must say "undefined" rather than "zero rescues", which reads as a
    measured inability to repair.
    """
    module = _module()
    unseeded = module._summarize(
        "atsolver", "S", [_row(regime="S", workload="s-1", satisfied=True)], 180.0
    )
    assert unseeded["repair_rescue_count"] is None
    assert unseeded["seed_contract_satisfaction_rate"] is None

    seeded_row = _row(regime="S", workload="s-1", satisfied=True)
    seeded_row["seeded_search_protocol_present"] = "true"
    seeded_row["repair_rescue"] = "true"
    seeded = module._summarize("best_of_n_seeded_atsolver", "S", [seeded_row], 180.0)
    assert seeded["repair_rescue_count"] == 1


def test_quality_table_reports_repair_over_recovery_opportunities() -> None:
    """The cross-system quality table must not compare a seeded-only statistic."""
    module = _module()
    triggered = _row(regime="S", workload="s-1", satisfied=True)
    triggered["execution_recovery_triggered"] = "true"
    triggered["execution_recovery_success"] = "true"
    missed = _row(regime="S", workload="s-2", satisfied=False)
    missed["execution_recovery_triggered"] = "true"

    summary = module._summarize("atsolver", "S", [triggered, missed], 180.0)
    assert summary["execution_recovery_trigger_count"] == 2
    assert summary["execution_recovery_success_count"] == 1
    assert summary["recovery_success_rate"] == 0.5

    rendered = module._repair({**summary, "system": "atsolver", "regime": "S"})
    assert rendered == "1/2"
    assert module._repair({"execution_recovery_trigger_count": 0}) == "--"


def test_repair_success_rate_is_conditioned_on_triggered_repairs() -> None:
    module = _module()
    rows = [
        _row(regime="S", workload=f"s-{index}", satisfied=index == 0)
        for index in range(4)
    ]
    rows[1]["execution_recovery_triggered"] = "true"
    rows[1]["execution_recovery_success"] = "true"
    rows[2]["execution_recovery_triggered"] = "true"

    summary = module._summary_rows(
        {"atsolver": rows},
        failure_penalty_sec=180.0,
    )

    assert summary[0]["recovery_success_rate"] == 0.5


def test_final_core_comparator_rejects_false_matched_total_calls_claim() -> None:
    module = _module()
    rows_by_system = {
        system: [_row(regime="S", workload="s-1", satisfied=True)]
        for system in module.CORE_SYSTEMS
    }
    rows_by_system["independent_best_of_total_calls_ablation"] = [
        _row(
            regime="S",
            workload="s-1",
            satisfied=True,
            proposal_budget=12,
            execution_budget=12,
        )
    ]

    try:
        module._paired_system_comparisons(
            rows_by_system,
            failure_penalty_sec=180.0,
            bootstrap_samples=100,
            seed=7,
        )
    except ValueError as exc:
        assert "matched-total-calls contrast has unequal declared budgets" in str(exc)
    else:
        raise AssertionError("false matched-total-calls claim was not rejected")


def test_final_core_failure_attribution_requires_oracle_evidence() -> None:
    module = _module()
    rows_by_system = {
        "atsolver": [
            _row(regime="S", workload="known-feasible", satisfied=False),
            _row(regime="M", workload="certified-infeasible", satisfied=False),
            _row(regime="Q", workload="unknown", satisfied=False),
        ]
    }
    oracle_rows = [
        {"workload_id": "known-feasible", "oracle_status": "FEASIBLE_CERTIFIED", "accepted_witness_count": 1},
        {"workload_id": "certified-infeasible", "oracle_status": "F1_CERTIFIED_INFEASIBLE", "accepted_witness_count": 0},
        {"workload_id": "unknown", "oracle_status": "ORACLE_UNKNOWN", "accepted_witness_count": 0},
    ]

    ledger, summary = module._failure_attribution(rows_by_system, oracle_rows)

    assert {row["failure_class"] for row in ledger} == {
        "CONFIRMED_MODEL_SEARCH_FAILURE",
        "MATHEMATICAL_OR_CONTRACT_INFEASIBLE",
        "ACTION_SPACE_FEASIBILITY_UNPROVEN",
    }
    assert sum(row["count"] for row in summary) == 3


def test_final_core_derives_evidence_bounded_three_way_registry() -> None:
    module = _module()
    rows_by_system = {
        system: [
            _row(
                regime="S",
                workload="witnessed",
                satisfied=system == "fixed_default",
            ),
            _row(
                regime="M",
                workload="infeasible",
                satisfied=False,
                rhs_compatibility_status="inconsistent",
                correct_fail_closed=True,
            ),
            _row(regime="Q", workload="unknown", satisfied=False),
        ]
        for system in module.CORE_SYSTEMS
    }

    registry = module._derive_evidence_registry(rows_by_system)
    status = {row["workload_id"]: row["oracle_status"] for row in registry}
    ledger, _summary = module._failure_attribution(rows_by_system, registry)

    assert status == {
        "witnessed": "FEASIBLE_CERTIFIED",
        "infeasible": "F1_CERTIFIED_INFEASIBLE",
        "unknown": "ORACLE_UNKNOWN",
    }
    atsolver = {
        row["workload_id"]: row["failure_class"]
        for row in ledger
        if row["system_id"] == "atsolver"
    }
    assert atsolver == {
        "witnessed": "CONFIRMED_MODEL_SEARCH_FAILURE",
        "infeasible": "MATHEMATICAL_OR_CONTRACT_INFEASIBLE",
        "unknown": "ACTION_SPACE_FEASIBILITY_UNPROVEN",
    }


def test_infrastructure_loss_is_not_relabelled_as_a_search_failure() -> None:
    """A crashed worker on a witnessed unit must not read as a policy failure.

    Appendix D.6 keeps infrastructure incidents out of the solver-failure
    classes. Without that separation, a unit some other system solved would turn
    every lost run on it into CONFIRMED_MODEL_SEARCH_FAILURE, which is the one
    label that directly indicts the method.
    """

    module = _module()
    rows_by_system = {
        system: [
            _row(
                regime="S",
                workload="witnessed",
                satisfied=system == "fixed_default",
                infrastructure_failure=system == "atsolver",
            )
        ]
        for system in module.CORE_SYSTEMS
    }

    registry = module._derive_evidence_registry(rows_by_system)
    ledger, _summary = module._failure_attribution(rows_by_system, registry)
    by_system = {row["system_id"]: row["failure_class"] for row in ledger}

    assert by_system["atsolver"] == "INFRASTRUCTURE_INCIDENT"
    # The unit is still certified feasible, and other systems keep their class.
    assert by_system["direct_one_shot"] == "CONFIRMED_MODEL_SEARCH_FAILURE"
    assert by_system["fixed_default"] == "SATISFIED"

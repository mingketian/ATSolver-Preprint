from __future__ import annotations

import copy
from pathlib import Path
import json
import hashlib
import platform

import pytest

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.schemas import FormalActionProposal
from agentic_solver.formal_protocol.study_constants import (
    PRIMARY_S198_WORKLOAD_IDS_SHA256,
)
from agentic_solver.formal_protocol.preflight import (
    PROVIDER_FREE_NATIVE_SMOKE_ACTIVE_ARMS,
    _core_prompt_protocol_valid,
    _expected_population_split,
    _native_plan_violations,
    _rq1_matched_feedback_valid,
    _rq2_fixed_parent_protocol_valid,
    _rq3_m_control_calibration_valid,
    _rq3_m_primary_protocol_valid,
    _rq3_q_secondary_protocol_valid,
    _sensitivity_protocol_valid,
)
from agentic_solver.formal_protocol.native_execution import (
    validate_native_build_receipt_sources,
)
from agentic_solver.formal_protocol.arm_selection import (
    FINAL_NATIVE_PILOT_RQ1_ARMS,
    FINAL_NATIVE_PILOT_RQ3_ARMS,
    PRIMARY_RQ3_M_ARMS,
)
from tools.freeze_final_native_study import (
    QUALIFIED_GOVERNANCE_ONLY_FILES,
    _promote_population_candidate,
    _validate_governance_only_delta,
)


ROOT = Path(__file__).resolve().parents[1]


def test_generated_native_pilot_is_two_s_one_m_one_q() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/four_workload_minimax_pilot.candidate.json",
        require_frozen=False,
    )

    regimes = [item.workload.contract.regime for item in plan.workloads]
    assert sorted(regimes) == ["M", "Q", "S", "S"]
    assert plan.purpose == "development_pilot"
    assert plan.rq1_arms == FINAL_NATIVE_PILOT_RQ1_ARMS
    assert plan.evaluation_panel["active_agent_arms"] == {
        "RQ3_M": FINAL_NATIVE_PILOT_RQ3_ARMS,
        "RQ3_Q": FINAL_NATIVE_PILOT_RQ3_ARMS,
    }
    q_workload = next(
        item.workload for item in plan.workloads if item.workload.contract.regime == "Q"
    )
    assert q_workload.contract.system_count == 3
    assert len(q_workload.case_specs) == 3
    assert len(q_workload.provenance_sha256s) == 3
    disjoint = plan.evaluation_panel["evaluation_disjoint_selection"]
    assert disjoint["identity_key"] == "matrix_sha256"
    assert len(disjoint["excluded_provenance_sha256s"]) == 2
    assert plan.evaluation_panel["pilot_system_scope"] == "final_native_systems_only"
    assert plan.evaluation_panel["expert_prior_condition"] == "expert_guided"
    assert plan.evaluation_panel["expert_prior_enabled"] is True
    assert plan.evaluation_panel["formal_native_resources_required"] is True
    snapshot = json.loads(
        (
            ROOT
            / "configs/formal_protocol/final_native_study/implementation_snapshot.candidate.json"
        ).read_text(encoding="utf-8")
    )
    assert plan.protocol_sha256 == snapshot["snapshot_sha256"]
    assert plan.evaluation_panel["implementation_sha256"] == snapshot["snapshot_sha256"]
    assert plan.provider.timeout_sec == 90.0
    assert plan.seeds == [0]
    assert plan.bootstrap_samples == 10_000
    assert plan.retiming_repeats == 7
    assert all(
        item.workload.contract.execution_platform == "autopcg_native_v1"
        for item in plan.workloads
    )


def test_native_pilot_builder_is_provenance_idempotent(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scripts import build_final_native_pilot_plan as builder

    source_path = (
        ROOT
        / "configs/formal_protocol/final_native_study/"
        "four_workload_minimax_pilot.candidate.json"
    )
    source = load_campaign_plan(source_path, require_frozen=False)
    native_binding = source.evaluation_panel["native_driver_binding"]
    monkeypatch.setattr(
        builder,
        "_native_driver_binding",
        lambda *_args, **_kwargs: native_binding,
    )
    first_path = tmp_path / "pilot-first.json"
    second_path = tmp_path / "pilot-second.json"
    common = [
        "--protocol-sha256",
        source.protocol_sha256,
        "--source-population",
        str(
            ROOT
            / "configs/formal_protocol/population_manifest.suitesparse_v3_candidate.json"
        ),
        "--evaluation-population",
        str(
            ROOT
            / "configs/formal_protocol/final_native_study/"
            "confirmatory_outcome_blind_454_140_34/population_manifest.candidate.json"
        ),
    ]

    assert builder.main(
        ["--source-plan", str(source_path), "--output", str(first_path), *common]
    ) == 0
    first = load_campaign_plan(first_path, require_frozen=False)
    assert (
        first.evaluation_panel["expert_prior_sha256"]
        == EXPERT_PRIOR_SOURCE_SHA256
    )
    assert builder.main(
        ["--source-plan", str(first_path), "--output", str(second_path), *common]
    ) == 0
    second = load_campaign_plan(second_path, require_frozen=False)

    assert second.plan_sha256 == first.plan_sha256
    assert first.seeded_repair_protocol.scheduling_rule == (
        "shared_sequential_full_history_v1"
    )
    assert first.sequential_atsolver_protocol is not None
    assert (
        second.evaluation_panel["source_pilot_plan_sha256"]
        == first.evaluation_panel["source_pilot_plan_sha256"]
    )


def test_provider_free_smoke_uses_only_native_typed_controls() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/four_workload_numeric_smoke.candidate.json",
        require_frozen=False,
    )
    assert plan.provider.provider == "scripted"
    assert plan.evaluation_panel["pilot_role"] == "provider_free_native_mechanics"
    assert plan.evaluation_panel["formal_native_resources_required"] is False
    assert plan.rq1_arms == ["package_default"]
    assert plan.evaluation_panel["active_agent_arms"] == (
        PROVIDER_FREE_NATIVE_SMOKE_ACTIVE_ARMS
    )
    estimate = estimate_campaign_cost(plan)
    assert estimate["assigned_upper_bounds"]["provider_calls"] == 0


def test_sensitivity_grid_is_prespecified_ofat() -> None:
    """One factor at a time, each axis bracketing the confirmatory default.

    The values follow the default rather than standing on their own: at R=N=3
    the repair-slack points are the smallest slack on which sequential feedback
    exists and the budget the population declares, the Best-of-N points sit
    strictly above the matched width, and the frontier point is the initial
    width, which is the widest frontier the seeded protocol permits.
    """

    from scripts.build_final_core_comparison_plans import sensitivity_settings

    rows = sensitivity_settings()
    assert [(row[0], row[1]) for row in rows] == [
        ("repair_slack", 2),
        ("repair_slack", 6),
        ("best_of_n_width", 6),
        ("best_of_n_width", 12),
        ("frontier_width", 3),
    ]


def test_a_frontier_can_never_be_wider_than_the_pool_it_prunes() -> None:
    """The frontier axis is bounded by the initial width, not by a literal.

    ``SeededRepairProtocol`` rejects a frontier wider than the initial width, so
    a grid that names one produces a plan that cannot be built. The axis reads
    the width instead, and drops the point entirely when there is nothing above
    the default to sweep to.
    """

    from agentic_solver.formal_protocol.schemas import SeededRepairProtocol
    from scripts.build_final_core_comparison_plans import sensitivity_settings

    for initial in (2, 3, 8):
        seeded = SeededRepairProtocol(
            initial_width=initial, frontier_width=2, repairs_per_branch=2
        )
        widths = [row[1] for row in sensitivity_settings(seeded) if row[0] == "frontier_width"]
        assert all(width <= initial for width in widths)
        assert widths == ([] if initial <= 2 else [initial])


def test_rq2_feedback_source_has_its_own_development_split() -> None:
    assert _expected_population_split(
        mode="calibration",
        comparison_protocol="rq2_feedback_source_v1",
    ) == "development_feedback_source"
    assert _expected_population_split(
        mode="calibration",
        comparison_protocol="rq3_m_development_portfolio_probe_v1",
    ) == "development"
    assert _expected_population_split(
        mode="corpus",
        comparison_protocol="rq4_native_corpus_v1",
    ) == "experience_corpus"


def test_native_rag_corpus_plan_is_current_hash_single_policy_evidence() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/rag/native_rag_corpus_campaign.candidate.json",
        require_frozen=False,
    )
    snapshot = json.loads(
        (
            ROOT
            / "configs/formal_protocol/final_native_study/implementation_snapshot.candidate.json"
        ).read_text(encoding="utf-8")
    )

    assert plan.purpose == "experience_corpus_build"
    assert len(plan.workloads) == 51
    assert plan.seeds == [0]
    assert plan.rq1_arms == ["structured_free_parent"]
    assert plan.protocol_sha256 == snapshot["snapshot_sha256"]
    assert plan.evaluation_panel["incumbent_noise_margin_policy"] == "disabled_zero"
    assert all(
        item.workload.contract.execution_platform == "autopcg_native_v1"
        for item in plan.workloads
    )


def test_core_and_rag_views_remove_inactive_rq2_placeholders() -> None:
    paths = [
        ROOT
        / "configs/formal_protocol/final_native_study/core_systems/atsolver.candidate.json",
        ROOT
        / "configs/formal_protocol/final_native_study/rag/native_rag_query_base.candidate.json",
    ]
    for path in paths:
        plan = load_campaign_plan(path, require_frozen=False)
        assert all("RQ2_F2" not in item.research_questions for item in plan.workloads)
        assert all(item.placebo_public_result is None for item in plan.workloads)
        assert all(
            item.placebo_source_provenance_sha256 is None for item in plan.workloads
        )
        assert all(
            item.fixed_action is None
            for item in plan.workloads
            if item.research_questions in (["RQ1"], ["RQ4"])
        )


def test_core_plan_cost_estimator_recognizes_separate_ofat_grid() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/core_systems/atsolver.candidate.json",
        require_frozen=False,
    )
    estimate = estimate_campaign_cost(
        plan.model_copy(update={"status": "frozen"}),
    )

    assert estimate["contract_grid_expanded"] is False
    assert estimate["separate_sensitivity_grid_prespecified"] is True
    assert estimate["final_budget_eligible"] is True


def test_teacher_direct_and_expert_guided_baselines_are_separate_plans() -> None:
    root = ROOT / "configs/formal_protocol/final_native_study/core_systems"
    expected = {
        "direct_one_shot": ("one_shot", "direct", False),
        "direct_best_of_n": ("independent_best_of_n", "direct", False),
        "expert_guided_one_shot": ("one_shot", "expert_guided", True),
        "expert_guided_best_of_n": (
            "independent_best_of_n",
            "expert_guided",
            True,
        ),
    }
    for system_id, (arm, condition, enabled) in expected.items():
        plan = load_campaign_plan(root / f"{system_id}.candidate.json", require_frozen=False)
        panel = plan.evaluation_panel
        assert plan.rq1_arms == [arm]
        assert panel["comparison_system_id"] == system_id
        assert panel["expert_prior_condition"] == condition
        assert panel["expert_prior_enabled"] is enabled
        assert (panel["expert_prior_sha256"] is not None) is enabled
        assert _core_prompt_protocol_valid(plan, current_protocol=True)


def test_five_generated_sensitivity_plans_match_exact_ofat_protocol() -> None:
    paths = sorted(
        (ROOT / "configs/formal_protocol/final_native_study/sensitivity").glob(
            "*.candidate.json"
        )
    )
    assert len(paths) == 5
    plans = [load_campaign_plan(path, require_frozen=False) for path in paths]
    assert all(_sensitivity_protocol_valid(plan) for plan in plans)
    estimates = [
        estimate_campaign_cost(plan.model_copy(update={"status": "frozen"}))
        for plan in plans
    ]
    assert all(
        estimate["individual_sensitivity_plan_prespecified"] is True
        for estimate in estimates
    )
    assert all(estimate["final_budget_eligible"] is True for estimate in estimates)

    invalid = plans[0].model_copy(update={"horizon": 99})
    assert _sensitivity_protocol_valid(invalid) is False


def test_rag_query_cost_estimate_has_exactly_two_matched_arms() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/rag/native_rag_query_base.candidate.json",
        require_frozen=False,
    )
    estimate = estimate_campaign_cost(plan)
    expected_calls = 2 * sum(
        item.workload.contract.proposal_budget for item in plan.workloads
    )

    assert estimate["assigned_upper_bounds"]["provider_calls"] == expected_calls
    assert estimate["assigned_upper_bounds"]["trusted_execution_opportunities"] == (
        2
        * sum(
            item.workload.contract.trusted_execution_budget
            for item in plan.workloads
        )
    )


def test_core_builder_accepts_separate_rag_query_template(
    tmp_path: Path, monkeypatch
) -> None:
    from scripts import build_final_core_comparison_plans as builder

    core_template = (
        ROOT
        / "configs/formal_protocol/final_native_study/core_systems/"
        "all_seven_systems.candidate.json"
    )
    query_template = (
        ROOT
        / "configs/formal_protocol/final_native_study/rag/"
        "native_rag_query_base.candidate.json"
    )
    corpus_template = (
        ROOT
        / "configs/formal_protocol/final_native_study/rag/"
        "native_rag_corpus_campaign.candidate.json"
    )
    source = load_campaign_plan(core_template, require_frozen=False)
    native_binding = source.evaluation_panel["native_driver_binding"]
    monkeypatch.setattr(
        builder,
        "_native_driver_binding",
        lambda *_args, **_kwargs: native_binding,
    )

    arguments = [
            "--template-plan",
            str(core_template),
            "--output-dir",
            str(tmp_path / "core"),
            "--rag-output-dir",
            str(tmp_path / "rag"),
            "--rag-query-template-plan",
            str(query_template),
            "--rag-corpus-template-plan",
            str(corpus_template),
            "--implementation-sha256",
            source.protocol_sha256,
            "--protocol-sha256",
            source.protocol_sha256,
            "--benchmark-evidence-tier",
            "secondary_posthoc_curated",
            "--seeds",
            "0",
        ]
    assert builder.main(arguments) == 0

    query = load_campaign_plan(
        tmp_path / "rag/native_rag_query_base.candidate.json",
        require_frozen=False,
    )
    corpus = load_campaign_plan(
        tmp_path / "rag/native_rag_corpus_campaign.candidate.json",
        require_frozen=False,
    )
    index = json.loads((tmp_path / "core/PLAN_INDEX.json").read_text())
    seeded = load_campaign_plan(
        tmp_path / "core/best_of_n_seeded_atsolver.candidate.json",
        require_frozen=False,
    )
    assert len(query.workloads) == 20
    assert all(item.research_questions == ["RQ4"] for item in query.workloads)
    assert len(corpus.workloads) == 51
    assert query.retiming_repeats is None
    assert corpus.retiming_repeats is None
    assert all(
        load_campaign_plan(path, require_frozen=False).retiming_repeats is None
        for path in (tmp_path / "core").glob("*.candidate.json")
    )
    assert index["rag_query_template_plan"] == str(query_template.relative_to(ROOT))
    assert seeded.seeded_repair_protocol.scheduling_rule == (
        "shared_sequential_full_history_v1"
    )
    assert seeded.sequential_atsolver_protocol is not None

    corpus_sha256 = corpus.plan_sha256
    assert builder.main(arguments) == 0
    rebuilt_corpus = load_campaign_plan(
        tmp_path / "rag/native_rag_corpus_campaign.candidate.json",
        require_frozen=False,
    )
    assert rebuilt_corpus.plan_sha256 == corpus_sha256


def test_mechanism_plans_are_separate_and_staged_correctly() -> None:
    root = ROOT / "configs/formal_protocol/final_native_study/mechanisms"
    rq1 = load_campaign_plan(
        root / "rq1_matched_feedback.candidate.json",
        require_frozen=False,
    )
    rq2 = load_campaign_plan(root / "rq2_fixed_parent_template.candidate.json", require_frozen=False)
    rq3m = load_campaign_plan(root / "rq3_m_native_amortization.candidate.json", require_frozen=False)
    rq3_source = load_campaign_plan(
        root / "rq3_m_development_source.candidate.json", require_frozen=False
    )
    rq3q = load_campaign_plan(root / "rq3_q_native_lifecycle.candidate.json", require_frozen=False)
    rq3q_policy = load_campaign_plan(
        root / "rq3_q_policy_transition.candidate.json", require_frozen=False
    )
    rq1_budget_plans = [
        load_campaign_plan(
            root / f"rq1_budget_sensitivity_b{budget}.candidate.json",
            require_frozen=False,
        )
        for budget in (2, 8)
    ]

    assert rq1.rq1_arms == [
        "one_shot",
        "independent_best_of_n",
        "state_only_sequential",
        "scalar_sequential",
        "structured_free_parent",
    ]
    assert rq1.horizon == rq1.best_of_n_width == 4
    assert _rq1_matched_feedback_valid(rq1)
    assert _core_prompt_protocol_valid(rq1, current_protocol=True)
    assert all(item.workload.contract.regime == "S" for item in rq1.workloads)
    assert len(rq1.workloads) == 198
    assert rq1.evaluation_panel["prespecified_panel_identity_sha256"] == (
        PRIMARY_S198_WORKLOAD_IDS_SHA256
    )
    assert rq1.evaluation_panel["evidence_tier"] == "confirmatory_mechanism"
    assert all(item.workload.contract.proposal_budget == 4 for item in rq1.workloads)
    assert all(item.workload.contract.trusted_execution_budget == 4 for item in rq1.workloads)
    assert {item.workload.contract.target_tolerance for item in rq1.workloads} == {1e-8}
    assert set(rq1.evaluation_panel["matched_dimensions"]) == {
        "workload_contract",
        "initial_public_workload_card",
        "frozen_provider_model",
        "system_authority",
        "typed_action_schema",
        "decoding_configuration",
        "proposal_budget",
        "trusted_execution_budget",
    }
    assert all(_rq1_matched_feedback_valid(plan) for plan in rq1_budget_plans)
    assert all(
        _core_prompt_protocol_valid(plan, current_protocol=True)
        for plan in rq1_budget_plans
    )
    assert rq2.f2_eligibility_rule == "prespecified_parent_failure"
    assert len(rq2.workloads) == 198
    assert len(
        {
            provenance
            for item in rq2.workloads
            for provenance in item.workload.provenance_sha256s
        }
    ) == 198
    assert rq2.evaluation_panel["candidate_parent_count"] == 198
    assert rq2.evaluation_panel["prespecified_panel_identity_sha256"] == (
        PRIMARY_S198_WORKLOAD_IDS_SHA256
    )
    assert rq2.evaluation_panel["evidence_tier"] == (
        "confirmatory_mechanism_after_placebo_binding"
    )
    assert _rq2_fixed_parent_protocol_valid(rq2)
    assert not _rq2_fixed_parent_protocol_valid(
        rq2.model_copy(update={"workloads": rq2.workloads[:-1]})
    )
    assert rq2.evaluation_panel["execution_readiness"].startswith("blocked_until")
    assert rq2.evaluation_panel["fixed_parent_protocol"] == (
        "native_gmres_none_max_iter_2_v1"
    )
    for item in rq2.workloads:
        action = item.fixed_action
        assert action is not None and action.action is not None
        assert action.action.backend == "hypre_native_session"
        assert action.action.configuration == {
            "solver": {"method": "gmres", "max_iter": 2, "krylov_dim": 30},
            "preconditioner": {"family": "none"},
        }
        assert action.lifecycle is not None
        assert action.lifecycle.model_dump(mode="python") == {
            "initial_guess": "zero",
                "setup_operation": "build",
                "rhs_per_setup": 1,
                "native_rhs_block_size": 1,
                "krylov_recycle_dimension": 0,
            }
    assert rq3m.evaluation_panel["active_agent_arms"]["RQ3_M"] == PRIMARY_RQ3_M_ARMS
    assert _rq3_m_primary_protocol_valid(rq3m)
    assert all(item.workload.contract.proposal_budget == 4 for item in rq3m.workloads)
    assert all(
        item.workload.contract.trusted_execution_budget == 4
        for item in rq3m.workloads
    )
    assert {item.workload.contract.rhs_count for item in rq3m.workloads} == {
        2,
        4,
        8,
        16,
        32,
    }
    assert rq3m.evaluation_panel["accounting_only_arms"] == ["rebuild_every_rhs"]
    assert _rq3_m_control_calibration_valid(rq3_source)
    assert rq3_source.purpose == "development_pilot"
    assert rq3_source.evaluation_panel["provider_calls_expected"] == 0
    assert {item.workload.contract.rhs_count for item in rq3_source.workloads} == {
        2,
        4,
        8,
        16,
        32,
    }
    assert all(item.workload.contract.regime == "Q" for item in rq3q.workloads)
    assert rq3q.evaluation_panel["active_agent_arms"]["RQ3_Q"] == [
        "cold_static",
        "warm_start",
        "policy_carryover",
        "carryover_prespecified_rebuild",
        "cross_matrix_setup_reuse",
        "setup_reuse_krylov_recycling",
        "joint_structured",
    ]
    assert rq3q.evaluation_panel["cross_matrix_setup_reuse"] is True
    assert rq3q.evaluation_panel["krylov_recycling"] is True
    assert len(rq3q.workloads) == 19
    assert rq3q.evaluation_panel["source_q_workload_count"] == 34
    assert rq3q.evaluation_panel["eligible_q_workload_count"] == 19
    assert rq3q.evaluation_panel["excluded_identical_operator_workload_count"] == 8
    assert rq3q.evaluation_panel["excluded_mixed_transition_workload_count"] == 7
    assert _rq3_q_secondary_protocol_valid(rq3q)
    assert all(item.workload.contract.regime == "Q" for item in rq3q_policy.workloads)
    assert rq3q_policy.evaluation_panel["active_agent_arms"]["RQ3_Q"] == [
        "cold_static",
        "warm_start",
        "policy_carryover",
        "carryover_prespecified_rebuild",
        "joint_structured",
    ]
    assert rq3q_policy.evaluation_panel["cross_matrix_setup_reuse"] is False
    assert rq3q_policy.evaluation_panel["krylov_recycling"] is False
    assert len(rq3q_policy.workloads) == 7
    assert rq3q_policy.evaluation_panel["source_q_workload_count"] == 34
    assert rq3q_policy.evaluation_panel["eligible_q_workload_count"] == 7
    assert rq3q_policy.evaluation_panel["excluded_identical_operator_workload_count"] == 8
    assert rq3q_policy.evaluation_panel["excluded_all_changed_workload_count"] == 19
    assert _rq3_q_secondary_protocol_valid(rq3q_policy)
    contaminated_cross_matrix_plan = rq3q.model_copy(
        update={"workloads": [*rq3q.workloads, rq3q_policy.workloads[0]]}
    )
    assert not _rq3_q_secondary_protocol_valid(contaminated_cross_matrix_plan)
    contaminated_policy_panel = {
        **rq3q_policy.evaluation_panel,
        "active_agent_arms": {
            "RQ3_Q": [
                *rq3q_policy.evaluation_panel["active_agent_arms"]["RQ3_Q"],
                "cross_matrix_setup_reuse",
            ]
        },
    }
    assert not _rq3_q_secondary_protocol_valid(
        rq3q_policy.model_copy(update={"evaluation_panel": contaminated_policy_panel})
    )
    assert len(rq3m.workloads) == 140

    estimate = estimate_campaign_cost(rq3m)
    expected_member_solves = 19 * len(rq3m.seeds) * sum(
        item.workload.contract.rhs_count for item in rq3m.workloads
    )
    assert estimate["assigned_upper_bounds"]["provider_calls"] == (
        5 * len(rq3m.seeds) * len(rq3m.workloads)
    )
    assert (
        estimate["assigned_upper_bounds"]["backend_member_solve_opportunities"]
        == expected_member_solves
    )
    source_estimate = estimate_campaign_cost(rq3_source)
    assert source_estimate["assigned_upper_bounds"]["provider_calls"] == 0


def test_pilot_preflight_rejects_stale_native_receipt_binding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/four_workload_minimax_pilot.candidate.json",
        require_frozen=False,
    )
    panel = dict(plan.evaluation_panel)
    binding = dict(panel["native_driver_binding"])
    hypre = dict(binding["hypre"])
    hypre["receipt_sha256"] = "0" * 64
    binding["hypre"] = hypre
    panel["native_driver_binding"] = binding
    stale = plan.model_copy(update={"evaluation_panel": panel})

    # A clean source release intentionally excludes locally compiled native
    # binaries.  Materialize minimal executable/receipt paths so this test
    # reaches the hash-binding check instead of depending on developer state.
    for environment_name, executable_name in (
        ("ATSOLVER_HYPRE_NATIVE_EXECUTABLE", "hypre-driver"),
        ("ATSOLVER_SUPERLU_SERIAL_EXECUTABLE", "superlu-driver"),
    ):
        executable = tmp_path / executable_name
        executable.write_text("test executable\n", encoding="utf-8")
        executable.chmod(0o700)
        Path(f"{executable}.receipt.json").write_text(
            '{"status":"test-only"}\n', encoding="utf-8"
        )
        monkeypatch.setenv(environment_name, str(executable))

    violations = _native_plan_violations(plan=stale, repo_root=ROOT, mode="pilot")

    assert "native_runtime_binding_invalid:ValueError" in violations


def test_pilot_preflight_rejects_invalid_hypre_multi_rhs_fixed_action() -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/four_workload_minimax_pilot.candidate.json",
        require_frozen=False,
    )
    workloads = list(plan.workloads)
    index = next(
        index
        for index, item in enumerate(workloads)
        if item.workload.contract.regime == "M" and item.fixed_action is not None
    )
    item = workloads[index]
    payload = item.fixed_action.model_dump(mode="python")
    payload["lifecycle"]["native_rhs_block_size"] = item.workload.contract.rhs_count
    invalid = FormalActionProposal.model_validate(payload, strict=True)
    workloads[index] = item.model_copy(update={"fixed_action": invalid})
    invalid_plan = plan.model_copy(update={"workloads": workloads})

    violations = _native_plan_violations(
        plan=invalid_plan,
        repo_root=ROOT,
        mode="pilot",
    )

    assert (
        "native_fixed_action_contract_invalid:"
        "hypre_native_rhs_block_size_must_equal_one"
    ) in violations


def test_live_pilot_preflight_requires_formal_linux_resources(monkeypatch) -> None:
    plan = load_campaign_plan(
        ROOT
        / "configs/formal_protocol/final_native_study/four_workload_minimax_pilot.candidate.json",
        require_frozen=False,
    )
    monkeypatch.delenv("ATSOLVER_NATIVE_RESOURCE_MODE", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")

    violations = _native_plan_violations(plan=plan, repo_root=ROOT, mode="pilot")

    assert "native_formal_linux_required" in violations
    assert "native_formal_resource_mode_missing" in violations


def test_live_pilot_launcher_preflights_before_requesting_key() -> None:
    launcher = (
        ROOT / "scripts/run_final_native_pilot_secure_prompt.sh"
    ).read_text(encoding="utf-8")

    assert launcher.index("--allow-missing-live-key") < launcher.index("read -r -s")
    assert "ATSOLVER_NATIVE_RESOURCE_MODE=development" not in launcher
    assert launcher.index("run_formal_campaign") < launcher.index(
        "aggregate_formal_campaign"
    ) < launcher.index("postflight_final_native_campaign")
    assert "unset MINIMAX_API_KEY MINIMAX_IO_API_KEY" in launcher
    assert 'PYTHON_BIN="$(command -v python3 || true)"' in launcher
    assert '"$PYTHON_BIN" -m agentic_solver.cli.run_formal_campaign' in launcher


def test_final_core_launcher_is_a_complete_fail_closed_pipeline() -> None:
    launcher = (
        ROOT / "scripts/run_final_core_system_secure_prompt.sh"
    ).read_text(encoding="utf-8")

    assert "--population" in launcher
    assert launcher.index("--allow-missing-live-key") < launcher.index("read -r -s")
    assert launcher.index("preflight_formal_campaign") < launcher.index(
        "run_final_core_system.py"
    ) < launcher.index("aggregate_formal_campaign") < launcher.index(
        "postflight_final_native_campaign"
    )
    assert "retime_formal_campaign" not in launcher
    assert "--retiming-summary" not in launcher
    assert "RUN_ARGS+=(--allow-live-api)" in launcher
    assert "formal campaign output already exists" in launcher
    assert "unset MINIMAX_API_KEY MINIMAX_IO_API_KEY" in launcher
    assert 'PYTHON_BIN="$(command -v python3 || true)"' in launcher
    assert '"$PYTHON_BIN"' in launcher


def test_slurm_formal_shard_enables_supported_live_providers() -> None:
    runner = (ROOT / "tools/run_slurm_formal_shard.py").read_text(encoding="utf-8")

    assert 'provider.provider in {"minimax", "gemini", "anthropic", "openai"}' in runner


def test_atomic_freeze_rejects_alias_only_population() -> None:
    with pytest.raises(ValueError, match="publication schema"):
        _promote_population_candidate(
            {
                "status": "pass",
                "case_count": 1,
                "rows": [{"benchmark_spec_sha256": "0" * 64}],
            },
            governance={"approval_record": "test"},
        )


def test_atomic_population_promotion_does_not_mutate_candidate() -> None:
    population_path = ROOT / (
        "configs/formal_protocol/final_native_study/"
        "confirmatory_outcome_blind_454_140_34/population_manifest.candidate.json"
    )
    candidate = json.loads(population_path.read_text(encoding="utf-8"))
    original = copy.deepcopy(candidate)
    governance = {"approval_record_candidate_sha256": "a" * 64}

    first = _promote_population_candidate(candidate, governance=governance)
    second = _promote_population_candidate(candidate, governance=governance)

    assert candidate == original
    assert first == second


def test_atomic_freeze_accepts_only_reviewed_governance_delta(
    tmp_path: Path,
) -> None:
    parent_files = [
        {"path": path, "sha256": "1" * 64}
        for path in sorted(QUALIFIED_GOVERNANCE_ONLY_FILES)
    ]
    current_files = [
        {"path": path, "sha256": "2" * 64}
        for path in sorted(QUALIFIED_GOVERNANCE_ONLY_FILES)
    ]
    parent_path = tmp_path / "parent.json"
    current_path = tmp_path / "current.json"
    parent_path.write_text(
        json.dumps({"snapshot_sha256": "a" * 64, "files": parent_files}),
        encoding="utf-8",
    )
    current_path.write_text(
        json.dumps({"snapshot_sha256": "b" * 64, "files": current_files}),
        encoding="utf-8",
    )

    delta = _validate_governance_only_delta(
        pilot_protocol_sha256="a" * 64,
        current_protocol_sha256="b" * 64,
        pilot_parent_snapshot_path=parent_path,
        current_snapshot_path=current_path,
    )
    assert delta["changed_files"] == sorted(QUALIFIED_GOVERNANCE_ONLY_FILES)
    assert delta["policy_execution_verifier_native_semantics_changed"] is False

    current_files.append({"path": "src/agentic_solver/formal_protocol/driver.py", "sha256": "3" * 64})
    current_path.write_text(
        json.dumps({"snapshot_sha256": "b" * 64, "files": current_files}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not the reviewed governance-only patch"):
        _validate_governance_only_delta(
            pilot_protocol_sha256="a" * 64,
            current_protocol_sha256="b" * 64,
            pilot_parent_snapshot_path=parent_path,
            current_snapshot_path=current_path,
        )


def test_native_receipt_source_closure_fails_before_execution(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    build_script = tmp_path / "build.sh"
    build_script.write_text("#!/bin/sh\n", encoding="utf-8")
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "sources": {str(source): digest(source)},
                "build_script": {
                    "resolved_path": str(build_script),
                    "sha256": digest(build_script),
                },
            }
        ),
        encoding="utf-8",
    )

    validate_native_build_receipt_sources(receipt)
    source.write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source closure drifted"):
        validate_native_build_receipt_sources(receipt)

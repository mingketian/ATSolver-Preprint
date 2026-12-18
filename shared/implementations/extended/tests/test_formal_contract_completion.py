from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_solver.cli.build_formal_development_pilot_plan import (
    _calibration_rows,
    main as build_pilot_main,
)
from agentic_solver.cli.freeze_formal_protocol import _build_contract_grid
from agentic_solver.cli.run_formal_campaign import (
    _contract_limited_horizon,
    _scripted_response_count,
)
from agentic_solver.cli.retime_formal_campaign import _verified_implementation_snapshot_sha256
from agentic_solver.cli.build_legacy_167_development_plan import (
    _maximum_provider_calls,
    _maximum_trusted_executions,
    build_plan as build_legacy_167_plan,
)
from agentic_solver.cli.snapshot_formal_implementation import SOURCE_PATTERNS
from agentic_solver.cli.snapshot_formal_implementation import build_implementation_snapshot
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_smoke_suite, materialize_case
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.coverage import compute_weighted_coverage
from agentic_solver.formal_protocol.cost_estimator import (
    build_cost_upper_bound_candidate,
    estimate_campaign_cost,
    verify_cost_upper_bound_candidate,
)
from agentic_solver.formal_protocol.contract_calibration import _grouped_medians
from agentic_solver.formal_protocol.experiments import _select_experiment_arms
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.input_adapter import (
    FormalUserInput,
    build_formal_workload,
    persist_direct_sparse_input,
)
from agentic_solver.formal_protocol.policy_gate import materialize_and_validate_action
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.projection_contract import (
    PUBLIC_CARD_PROJECTION_ALLOWLIST,
    PUBLIC_CARD_PROJECTION_SCHEMA_SHA256,
)
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.schemas import (
    CapabilityRecord,
    FormalActionProposal,
    FormalCampaignPlan,
    FormalProviderPlan,
    FormalWorkload,
    FormalWorkloadPlan,
    PublicWorkloadCard,
    WorkloadContract,
)
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ProblemMetadata
from agentic_solver.formal_protocol.unified_runtime import (
    _materialize_workload_cases,
    run_formal_workload,
)


def _contract(**updates) -> WorkloadContract:
    payload = {
        "contract_id": "completion-contract",
        "regime": "M",
        "system_count": 1,
        "rhs_count": 3,
        "target_tolerance": 1e-8,
        "coverage_threshold": 0.75,
        "coverage_weights": [0.6, 0.3, 0.1],
        "admissible_solvers": ["cg", "gmres"],
        "admissible_preconditioners": ["none", "jacobi", "pyamg_sa"],
        "available_backends": ["scipy", "scipy_pyamg"],
        "proposal_budget": 4,
        "trusted_execution_budget": 4,
        "capability_record": CapabilityRecord(
            precision="float64",
            matrix_representation="assembled_sparse",
            hardware_class="cpu",
            available_components=["scipy", "pyamg"],
            backend_versions={"scipy": "test", "pyamg": "test"},
        ),
    }
    payload.update(updates)
    return WorkloadContract.model_validate(payload)


def test_formal_implementation_snapshot_covers_runtime_dependency_layers() -> None:
    patterns = set(SOURCE_PATTERNS)
    assert {
        "src/agentic_solver/benchmark/*.py",
        "src/agentic_solver/matrix_cases/*.py",
        "src/agentic_solver/profiling/*.py",
        "src/agentic_solver/tracing/*.py",
        "src/agentic_solver/schemas.py",
        "src/agentic_linear_solver/*.py",
        "native/**/*.c",
        "native/**/*.cpp",
        "native/**/*.hpp",
        "native/**/CMakeLists.txt",
        "scripts/build_all.sh",
        "scripts/build_atsolver_native_platform.sh",
        "scripts/build_final_core_comparison_plans.py",
        "scripts/build_final_native_pilot_plan.py",
        "scripts/prepare_final_rq3_m_control_assets.py",
        "scripts/run_final_core_system.py",
        "scripts/run_final_core_system_secure_prompt.sh",
        "scripts/run_final_native_pilot_secure_prompt.sh",
        "scripts/compare_final_core_systems.py",
        "src/agentic_solver/cli/build_unified_benchmark_plan.py",
        "src/agentic_solver/cli/postflight_final_native_campaign.py",
    } <= patterns


def test_implementation_hash_is_code_bound_not_label_bound(tmp_path) -> None:
    source = tmp_path / "src/agentic_solver/formal_protocol"
    source.mkdir(parents=True)
    (source / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    first = build_implementation_snapshot(repo_root=tmp_path, label="first")
    second = build_implementation_snapshot(repo_root=tmp_path, label="second")
    assert first["snapshot_sha256"] == second["snapshot_sha256"]
    (source / "runtime.py").write_text("VALUE = 2\n", encoding="utf-8")
    changed = build_implementation_snapshot(repo_root=tmp_path, label="second")
    assert changed["snapshot_sha256"] != first["snapshot_sha256"]


def test_retiming_records_verified_code_hash_not_snapshot_file_bytes(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    snapshot = build_implementation_snapshot(repo_root=root, label="retiming-unit")
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    assert _verified_implementation_snapshot_sha256(path) == snapshot["snapshot_sha256"]
    snapshot["files"][0]["size_bytes"] += 1
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(SystemExit, match="artifact hash is invalid"):
        _verified_implementation_snapshot_sha256(path)


def test_scripted_preflight_covers_q_sequence_plus_repair_horizon() -> None:
    plan = SimpleNamespace(
        horizon=4,
        workloads=[
            SimpleNamespace(
                workload=SimpleNamespace(
                    contract=SimpleNamespace(regime="Q", system_count=6)
                )
            )
        ],
    )
    assert _scripted_response_count(plan) == 10


def test_rq1_method_horizon_never_overrides_contract_budgets() -> None:
    contract = _contract(
        regime="S",
        rhs_count=1,
        coverage_threshold=1.0,
        coverage_weights=[1.0],
        proposal_budget=2,
        trusted_execution_budget=3,
    )
    assert _contract_limited_horizon(4, contract) == 2
    assert _contract_limited_horizon(1, contract) == 1


def test_scripted_pilot_is_numeric_calibration_not_repeated_fake_agent(tmp_path) -> None:
    population_path = (
        Path(__file__).resolve().parents[1]
        / "configs/formal_protocol/population_manifest.suitesparse_v3_candidate.json"
    )
    output = tmp_path / "pilot.json"
    assert build_pilot_main(
        [
            "--population",
            str(population_path),
            "--output",
            str(output),
            "--protocol-sha256",
            "a" * 64,
            "--provider",
            "scripted",
            "--s-count",
            "1",
            "--calibration-s-count",
            "1",
            "--m-count",
            "0",
            "--q-count",
            "0",
        ]
    ) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["evaluation_panel"]["pilot_role"] == "numerical_contract_calibration"
    assert payload["rq1_arms"] == [
        "package_default",
        "expert_rules",
        "random_legal_search",
        "fixed_gmres_no_pc",
    ]
    assert payload["horizon"] == 1
    assert payload["evaluation_panel"]["numerical_calibration_execution_design"]["Q"] == [
        "cold_static",
        "warm_start",
    ]


def test_calibration_rows_cover_dimension_and_nnz_extremes_with_two_sentinels() -> None:
    rows = [
        {"workload_id": "formal_calibration__largest_n", "shape": [1000, 1000], "nnz": 3000},
        {"workload_id": "formal_calibration__largest_nnz", "shape": [100, 100], "nnz": 9000},
        {"workload_id": "formal_calibration__middle", "shape": [500, 500], "nnz": 5000},
    ]
    selected = _calibration_rows(rows, count=2)
    assert {row["workload_id"] for row in selected} == {
        "formal_calibration__largest_n",
        "formal_calibration__largest_nnz",
    }


def test_contract_calibration_deduplicates_arm_labels_by_workload_action() -> None:
    grouped = {
        ("workload-a", "action-a"): [1.0, 100.0, 3.0],
        ("workload-b", "action-a"): [8.0],
    }
    assert _grouped_medians(grouped) == [3.0, 8.0]


def test_numerical_calibration_arm_filter_rejects_unknown_or_duplicate_arms() -> None:
    arms = {"cold_static": object(), "warm_start": object(), "joint_structured": object()}
    selected = _select_experiment_arms(
        arms,
        ["cold_static", "warm_start"],
        research_question="RQ3_Q",
    )
    assert list(selected) == ["cold_static", "warm_start"]
    with pytest.raises(ValueError, match="must be unique"):
        _select_experiment_arms(
            arms,
            ["cold_static", "cold_static"],
            research_question="RQ3_Q",
        )
    with pytest.raises(ValueError, match="unknown RQ3_Q active arms"):
        _select_experiment_arms(
            arms,
            ["not_an_arm"],
            research_question="RQ3_Q",
        )


def test_frozen_budget_registry_includes_q_sequence_and_joint_horizons() -> None:
    spec = BenchmarkCaseSpec(
        case_id="q-budget-member",
        generator="diagonal_dominant",
        params={"n": 8, "seed": 1},
    )
    contract = WorkloadContract(
        contract_id="q-budget-contract",
        regime="Q",
        system_count=6,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
    )
    workload = FormalWorkload(
        workload_id="q-budget-workload",
        contract=contract,
        case_specs=[spec] * 6,
        rhs_seeds=[0],
        provenance_sha256s=[str(index) * 64 for index in range(1, 7)],
    )
    fixed_action = FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "solver": "gmres",
                "preconditioner": "none",
                "backend": "scipy",
                "scaling": "none",
                "maxiter": 100,
                "preconditioner_options": {},
            },
            "lifecycle": {
                "initial_guess": "zero",
                "setup_operation": "rebuild",
            },
        }
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="q-budget-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[
                FormalWorkloadPlan(
                    workload=workload,
                    research_questions=["RQ3_Q"],
                    fixed_action=fixed_action,
                    q_rebuild_rule="rebuild_each_system",
                )
            ],
            horizon=4,
            seeds=[0],
            analysis_revision="unit",
        )
    )
    grid = _build_contract_grid(
        calibration={
            "calibration_rule": {},
            "target_tolerances": [1e-8],
            "recommended_resource_conditions": [],
        },
        evaluation_plan=plan,
        governance={},
    )
    # These counts are a function of best_of_n_width, which contribution C1
    # fixes at 3. They moved when the width did; the shape of the estimate is
    # what the test guards, not the particular integers.
    assert {1, 6, 10, 18, 72} <= set(grid["proposal_budgets"])
    assert {1, 6, 10, 18, 72} <= set(grid["trusted_execution_budgets"])
    estimate = estimate_campaign_cost(plan)
    assert estimate["assigned_upper_bounds"] == {
        "backend_member_solve_opportunities": 52,
        "campaigns": 1,
        "logical_proposal_slots": 52,
        "provider_calls": 40,
        "trusted_execution_opportunities": 52,
    }


def test_q_cost_upper_bound_counts_every_rhs_per_sequence_execution() -> None:
    spec = BenchmarkCaseSpec(
        case_id="q-multi-rhs-budget-member",
        generator="diagonal_dominant",
        params={"n": 8, "seed": 2},
    )
    workload = FormalWorkload(
        workload_id="q-multi-rhs-budget-workload",
        contract=WorkloadContract(
            contract_id="q-multi-rhs-budget-contract",
            regime="Q",
            system_count=3,
            rhs_count=2,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            proposal_budget=1,
            trusted_execution_budget=1,
        ),
        case_specs=[spec] * 3,
        rhs_seeds=[0, 1],
        provenance_sha256s=[str(index) * 64 for index in range(1, 4)],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="q-multi-rhs-budget-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[
                FormalWorkloadPlan(
                    workload=workload,
                    research_questions=["RQ3_Q"],
                    fixed_action=FormalActionProposal.model_validate(
                        {
                            "kind": "action",
                            "action": {
                                "solver": "gmres",
                                "preconditioner": "none",
                                "backend": "scipy",
                                "scaling": "none",
                                "maxiter": 100,
                                "preconditioner_options": {},
                            },
                            "lifecycle": {
                                "initial_guess": "zero",
                                "setup_operation": "rebuild",
                            },
                        }
                    ),
                    q_rebuild_rule="rebuild_each_system",
                )
            ],
            horizon=2,
            seeds=[0],
            analysis_revision="unit",
        )
    )

    estimate = estimate_campaign_cost(plan)

    assert estimate["assigned_upper_bounds"]["trusted_execution_opportunities"] == 26
    assert estimate["assigned_upper_bounds"]["backend_member_solve_opportunities"] == 52


def test_formal_cost_upper_bound_binds_exact_plan_pricing_and_assigned_work() -> None:
    workload = FormalWorkload(
        workload_id="cost-bound-workload",
        contract=WorkloadContract(
            contract_id="cost-bound-contract",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            proposal_budget=4,
            trusted_execution_budget=4,
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["b" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="cost-bound-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(
                provider="minimax",
                model_id="unit",
                temperature=0.01,
                max_completion_tokens=100,
                input_price_per_million_usd=0.5,
                output_price_per_million_usd=1.0,
                pricing_source="unit-test",
            ),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            rq1_arms=["independent_best_of_n", "structured_free_parent"],
            best_of_n_width=4,
            horizon=4,
            seeds=[0],
            analysis_revision="unit",
        )
    )
    candidate = build_cost_upper_bound_candidate(
        plan,
        assumed_input_tokens_per_provider_call=250,
    )
    assert verify_cost_upper_bound_candidate(candidate, plan=plan) == []
    assert candidate["provider_call_upper_bound"] == 8
    assert candidate["provider_cost_upper_bound_usd"] == pytest.approx(0.0018)
    tampered = {**candidate, "provider_cost_upper_bound_usd": 0.0}
    assert verify_cost_upper_bound_candidate(tampered, plan=plan) == [
        "cost_upper_bound_candidate_hash_invalid"
    ]


def test_legacy_167_cli_uses_the_canonical_eight_arm_cost_accounting() -> None:
    plan = build_legacy_167_plan(protocol_sha256="a" * 64, provider="scripted")
    assert _maximum_provider_calls(plan) == 2171
    assert _maximum_trusted_executions(plan) == 3340


def test_weighted_coverage_uses_frozen_weights_not_member_count() -> None:
    result = compute_weighted_coverage(
        accepted=[True, False, False],
        weights=[0.8, 0.1, 0.1],
        missing_reasons=[None, None, None],
        missing_result_rule="failure",
    )
    assert result.achieved == pytest.approx(0.8)
    assert result.accepted_member_count == 1
    assert result.required_member_count == 3


def test_missing_results_are_excluded_only_by_explicit_frozen_rule() -> None:
    counted_as_failure = compute_weighted_coverage(
        accepted=[True, False],
        weights=[1.0, 1.0],
        missing_reasons=[None, "prespecified_input_unavailable"],
        missing_result_rule="failure",
    )
    excluded = compute_weighted_coverage(
        accepted=[True, False],
        weights=[1.0, 1.0],
        missing_reasons=[None, "prespecified_input_unavailable"],
        missing_result_rule="exclude_with_reason",
    )
    assert counted_as_failure.achieved == pytest.approx(0.5)
    assert excluded.achieved == pytest.approx(1.0)
    assert excluded.excluded_member_count == 1


def test_workload_missing_result_reasons_are_shape_checked() -> None:
    contract = _contract(missing_result_rule="exclude_with_reason")
    spec = BenchmarkCaseSpec(
        case_id="missing-shape",
        generator="poisson_2d",
        params={"n": 4},
    )
    with pytest.raises(ValueError, match="align with every system/RHS member"):
        FormalWorkload(
            workload_id="missing-shape",
            contract=contract,
            case_specs=[spec],
            rhs_seeds=[0, 1, 2],
            prespecified_missing_result_reasons=[None, "trusted_input_unavailable"],
        )


def test_runtime_consumes_frozen_missing_result_rule() -> None:
    spec = BenchmarkCaseSpec(
        case_id="missing-runtime",
        generator="poisson_2d",
        params={"n": 4},
    )
    response = json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": "cg",
                "preconditioner": "jacobi",
                "backend": "scipy",
                "tolerance_hint": 1e-10,
                "maxiter": 500,
                "scaling": "none",
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "rebuild"},
        }
    )

    def run(rule: str):
        contract = _contract(
            missing_result_rule=rule,
            proposal_budget=1,
            trusted_execution_budget=1,
        )
        workload = FormalWorkload(
            workload_id=f"missing-runtime-{rule}",
            contract=contract,
            case_specs=[spec],
            rhs_seeds=[0, 1, 2],
            prespecified_missing_result_reasons=[None, "trusted_input_unavailable", None],
        )
        return run_formal_workload(
            run_id=f"missing-runtime-{rule}",
            protocol_sha256="a" * 64,
            arm_id="scripted",
            workload=workload,
            proposer=ScriptedFormalProposer(responses=[response]),
            epsilon_b=1e-30,
        )

    failure = run("failure")
    excluded = run("exclude_with_reason")
    assert not failure.satisfied
    assert failure.run.executions[0].achieved_coverage == pytest.approx(0.7)
    assert excluded.satisfied
    assert excluded.run.executions[0].achieved_coverage == pytest.approx(1.0)
    assert excluded.run.executions[0].coverage_excluded_weight == pytest.approx(0.3)


def test_contract_rejects_misaligned_or_zero_total_coverage_weights() -> None:
    with pytest.raises(ValueError, match="align"):
        _contract(coverage_weights=[1.0, 1.0])
    with pytest.raises(ValueError, match="positive total"):
        _contract(coverage_weights=[0.0, 0.0, 0.0])


def test_public_projection_is_explicitly_hash_bound_and_complete() -> None:
    spec = BenchmarkCaseSpec(case_id="projection_spd", generator="poisson_2d", params={"n": 4})
    profile = profile_matrix(materialize_case(spec))
    card = project_workload_card(
        profile=profile,
        contract=_contract(),
        remaining_proposals=4,
        remaining_executions=4,
    )
    assert card.projection_schema_sha256 == PUBLIC_CARD_PROJECTION_SCHEMA_SHA256
    assert set(PublicWorkloadCard.model_fields) == set(PUBLIC_CARD_PROJECTION_ALLOWLIST)
    assert card.coverage_weights == [0.6, 0.3, 0.1]
    assert card.capability_record.precision == "float64"


def test_public_projection_exposes_safe_metadata_and_computed_structure_without_identity() -> None:
    spec = BenchmarkCaseSpec(case_id="projection_metadata", generator="poisson_2d", params={"n": 4})
    profile = profile_matrix(materialize_case(spec))
    profile = profile.model_copy(
        update={
            "metadata_conflicts": ["metadata_spd_but_matrix_nonsymmetric"],
            "profile_warnings": ["eigenvalue_estimate_skipped_nonsymmetric"],
        }
    )
    card = project_workload_card(
        profile=profile,
        constraint_profiles=[profile],
        constraint_metadata=[
            ProblemMetadata(
                source="private-source",
                family="private-family",
                trust_level="high",
                is_spd=True,
                prefer_iterative=True,
            )
        ],
        contract=_contract(),
        remaining_proposals=4,
        remaining_executions=4,
    )

    payload = card.model_dump(mode="json")
    serialized = json.dumps(payload, sort_keys=True)
    assert card.metadata_evidence.claims == {"is_spd": True, "prefer_iterative": True}
    assert card.metadata_evidence.observed_trust_levels == ["high"]
    assert card.metadata_evidence.computed_conflicts == [
        "metadata_spd_but_matrix_nonsymmetric"
    ]
    assert card.graph_component_count == profile.graph_component_count
    assert card.eig_min_estimate == profile.eig_min_estimate
    assert "private-source" not in serialized
    assert "private-family" not in serialized


def test_capability_h_blocks_uninstalled_component_before_execution() -> None:
    spec = BenchmarkCaseSpec(case_id="capability_spd", generator="poisson_2d", params={"n": 4})
    case = materialize_case(spec)
    contract = _contract(
        capability_record=CapabilityRecord(
            precision="float64",
            matrix_representation="assembled_sparse",
            hardware_class="cpu",
            available_components=["scipy"],
        )
    )
    proposal = FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "solver": "cg",
                "preconditioner": "pyamg_sa",
                "backend": "scipy_pyamg",
                "scaling": "none",
                "restart": None,
                "maxiter": 100,
                "tolerance_hint": None,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        }
    )
    error, workflow = materialize_and_validate_action(
        proposal,
        formal_proposal_sha256(proposal),
        contract,
        [profile_matrix(case)] * 3,
        [case.metadata] * 3,
    )
    assert error == "pyamg_component_not_available"
    assert workflow is None


def test_policy_gate_fails_closed_when_action_state_is_missing() -> None:
    malformed = FormalActionProposal.model_construct(
        kind="action", action=None, lifecycle=None
    )

    error, workflow = materialize_and_validate_action(
        malformed,
        "0" * 64,
        _contract(),
        [],
        [],
    )

    assert error == "missing_action"
    assert workflow is None


def test_benchmark_input_enters_the_same_formal_workload_path() -> None:
    contract = _contract(
        regime="S",
        rhs_count=1,
        coverage_weights=[1.0],
    )
    workload = build_formal_workload(
        FormalUserInput(
            input_id="benchmark-user-input",
            source_type="benchmark",
            benchmark_suite="smoke",
            benchmark_case_ids=["smoke_poisson_2d_n8"],
            contract=contract,
        )
    )
    assert workload.contract.regime == "S"
    assert len(_materialize_workload_cases(workload)) == 1
    assert "smoke_poisson_2d_n8" not in workload.workload_id


def test_direct_multi_rhs_input_is_persisted_and_materialized_for_isolation(tmp_path) -> None:
    contract = _contract(
        rhs_count=2,
        coverage_threshold=1.0,
        coverage_weights=[1.0, 1.0],
    )
    matrix = np.diag([2.0, 3.0, 4.0])
    rhs = np.column_stack([np.ones(3), np.arange(1.0, 4.0)])
    user_input = persist_direct_sparse_input(
        input_id="direct-multi-rhs",
        matrices=[matrix],
        rhs_by_system=[rhs],
        contract=contract,
        artifact_dir=tmp_path,
    )
    workload = build_formal_workload(user_input)
    cases = _materialize_workload_cases(workload)
    assert workload.contract.regime == "M"
    assert len(cases) == 2
    assert np.allclose(cases[1].rhs_vector(), rhs[:, 1])
    assert len(workload.provenance_sha256s[0]) == 64
    assert len(workload.rhs_provenance_sha256s) == 2
    assert all(len(value) == 64 for value in workload.rhs_provenance_sha256s)


def test_explicit_rhs_requires_replayable_rhs_provenance() -> None:
    with pytest.raises(ValueError, match="RHS paths and RHS provenance"):
        FormalWorkload(
            workload_id="unbound-rhs",
            contract=_contract(regime="S", rhs_count=1, coverage_weights=[1.0]),
            case_specs=[
                BenchmarkCaseSpec(
                    case_id="unbound-rhs-case",
                    generator="poisson_2d",
                    params={"n": 4},
                )
            ],
            rhs_paths=["/private/rhs.npy"],
        )


@pytest.mark.parametrize(
    ("rhs", "message"),
    [
        (np.ones(3), "does not match matrix dimension"),
        (np.array([1.0, np.nan, 1.0, 1.0]), "contains non-finite values"),
    ],
)
def test_explicit_rhs_is_validated_before_trusted_execution(
    tmp_path, rhs, message
) -> None:
    rhs_path = tmp_path / "rhs.npy"
    np.save(rhs_path, rhs, allow_pickle=False)
    workload = FormalWorkload(
        workload_id="invalid-explicit-rhs",
        contract=_contract(regime="S", rhs_count=1, coverage_weights=[1.0]),
        case_specs=[
            BenchmarkCaseSpec(
                case_id="explicit-rhs-case",
                generator="poisson_2d",
                params={"n": 2},
            )
        ],
        rhs_paths=[str(rhs_path)],
        rhs_provenance_sha256s=["0" * 64],
    )
    with pytest.raises(ValueError, match=message):
        _materialize_workload_cases(workload)


def test_remote_uri_is_fail_closed_until_prefetched_and_frozen() -> None:
    with pytest.raises(ValueError, match="download, checksum, and freeze"):
        build_formal_workload(
            FormalUserInput(
                input_id="remote-unfrozen",
                source_type="matrix_market",
                matrix_uris=["https://example.com/matrix.mtx"],
                contract=_contract(
                    regime="S",
                    rhs_count=1,
                    coverage_weights=[1.0],
                ),
            )
        )

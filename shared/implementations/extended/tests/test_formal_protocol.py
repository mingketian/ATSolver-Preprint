from __future__ import annotations

import json
import hashlib
import os
import signal
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import agentic_solver.formal_protocol.unified_runtime as unified_runtime
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, list_smoke_suite, materialize_case
from agentic_solver.cli.build_formal_campaign_plan_candidates import (
    _contract as _candidate_contract,
    _family_diverse_generated_panel,
    _m_plans,
    _q_sequence_order_key,
)
from agentic_solver.cli.build_formal_development_pilot_plan import (
    _calibration_rows,
    _contract as _pilot_contract,
    _excluded_provenance,
    _multi_rhs_rows,
    _sequence_groups,
)
from agentic_solver.cli.run_formal_campaign import _default_scripted_action
from agentic_solver.formal_protocol.analysis import holm_adjust, paired_comparison
from agentic_solver.formal_protocol.benchmark_audit import audit_benchmark_design
from agentic_solver.formal_protocol.aggregate import (
    _analysis_stratum,
    _campaign_rows,
    _contrast_pairs,
    _contract_memory_observed_bytes,
    _derive_deployment_horizon_costs,
    _paired_comparisons,
    _rhs_compatibility_status,
    _stratified_paired_comparisons,
    _summary,
    aggregate_campaign_tree,
)
from agentic_solver.formal_protocol.artifact_binding import seal_artifact, verify_sealed_artifact
from agentic_solver.formal_protocol.campaign_plan import (
    _verify_nullable_self_hash,
    audit_frozen_campaign_plan,
    bind_campaign_plan,
    load_campaign_plan,
    verify_campaign_plan,
)
from agentic_solver.formal_protocol.corpus_builder import _selected_accepted_execution
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.contract_binding import (
    _condition_summary,
    _ram_rejected,
    _time_rejected,
)
from agentic_solver.formal_protocol.contract_grid import (
    expand_development_binding_plan,
    expand_plan_over_contract_grid,
)
from agentic_solver.formal_protocol.contract_calibration import (
    _calibrate_incumbent_margin,
    _memory_observation,
    _next_execution_overhead_observation,
)
from agentic_solver.formal_protocol.controls import (
    AnchoredCostAwareProposer,
    ExpertRuleProposer,
    FixedGmresNoPreconditionerProposer,
    PackageDefaultProposer,
    RandomLegalProposer,
    SciPySparseDirectDefaultProposer,
)
from agentic_solver.formal_protocol.feedback import build_feedback_payload, validate_feedback_balance
from agentic_solver.formal_protocol.experiments import (
    _deterministic_arm_order,
    _fixed_parent_ineligibility_reason,
    run_frozen_rag_deployment_campaign,
    run_f2_fixed_parent_campaign,
    run_rq1_matched_campaign,
    run_rq3_m_campaign,
    run_rq3_q_campaign,
    run_rq4_frozen_retrieval_campaign,
)
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    balance_rq4_contexts,
    bind_frozen_corpus,
    canonical_context_bytes,
    card_compatibility_violations,
    retrieve_frozen_experience,
)
from agentic_solver.formal_protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint
from agentic_solver.formal_protocol.gates import evaluate_release_gate
from agentic_solver.formal_protocol.ledger import FormalRunLedger
from agentic_solver.formal_protocol.manifest import (
    bind_manifest,
    canonical_sha256,
    formal_proposal_sha256,
    verify_manifest,
)
from agentic_solver.formal_protocol.preflight import _timeouts_valid
from agentic_solver.formal_protocol.projector import (
    FORBIDDEN_PUBLIC_KEYS,
    assert_identity_free,
    project_public_feedback,
    project_workload_card,
)
from agentic_solver.formal_protocol.population import build_population_candidate
from agentic_solver.formal_protocol.preflight import (
    _pilot_scale_coverage,
    _provider_settings_valid,
    _secret_paths,
)
from agentic_solver.formal_protocol.placebo_bank import (
    attach_placebos_to_plan,
    build_placebo_bank,
    feedback_failure_stage,
    verify_placebo_bank,
)
from agentic_solver.formal_protocol.prompt_binding import resolve_live_prompt_condition
from agentic_solver.formal_protocol.plan_sealing import seal_campaign_plan
from agentic_solver.formal_protocol.plan_sealing import validate_plan_consistency
from agentic_solver.formal_protocol.proposer import (
    ChatFormalProposer,
    ProviderInfrastructureError,
    ScriptedFormalProposer,
    compact_prompt_payload,
    formal_action_tool,
    formal_messages,
    parse_formal_proposal,
    project_formal_tool_input,
)
from agentic_solver.providers.schemas import ProviderCallTrace
from agentic_solver.formal_protocol.readiness import _artifact_semantic_violations, audit_readiness
from agentic_solver.formal_protocol.reporting import load_completed_campaign, write_formal_campaign
from agentic_solver.formal_protocol.retiming import (
    _execution_component_cost_or_none,
    _load_checkpoint,
    _selected_private_proposals,
    _select_fresh_worker_winners,
)
from agentic_solver.formal_protocol.reproducibility import build_reproducibility_bundle
from agentic_solver.formal_protocol.registry import default_formal_arms
from agentic_solver.formal_protocol.runtime import run_formal_regime_s
from agentic_solver.formal_protocol.unified_runtime import (
    _TrustedActionOutcome,
    _aggregate_action_failure_label,
    _apply_action_resource_contract,
    _execute_trusted_action,
    _execute_trusted_action_isolated,
    _materialize_workload_cases,
    _strictly_improves_incumbent,
)
from agentic_solver.formal_protocol.schemas import (
    ArmSpec,
    ExecutionCharge,
    FormalActionProposal,
    FormalCampaignResult,
    FormalLifecycleEvent,
    FormalLifecycleIntent,
    FormalProtocolManifest,
    FormalCampaignPlan,
    FormalProviderPlan,
    FormalWorkloadPlan,
    FormalWorkload,
    FrozenExperienceCard,
    FrozenExperienceCorpus,
    FrozenExperienceEvidenceBinding,
    FormalWorkerAudit,
    GateCheck,
    IsolatedFormalWorkloadResult,
    ProposalCharge,
    ProvenanceBlock,
    SeededRepairProtocol,
    WorkloadContract,
)
from agentic_solver.formal_protocol.tuning_analysis import analyze_formal_tuning
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload
from agentic_solver.formal_protocol.verifier import validate_formal_solution
from agentic_solver.validation.failures import classify_failure
from agentic_solver.formal_protocol.worker import environment_fingerprint, run_formal_workload_isolated
from agentic_solver.formal_protocol.workload_summary import build_public_workload_summary
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import ExecutionTrace, MatrixProfile, ProblemMetadata, WorkflowSpec
from agentic_solver.formal_protocol.diagnosis import diagnose_public_feedback
from agentic_solver.workflows.policy_validation import validate_policy_workflow


def _native_abort_action_worker(**kwargs) -> None:
    # Signal the session is up before aborting. The runtime separates a worker
    # that dies before readiness from one that dies after it, because the first
    # never reached the numerics; this fake has to reach readiness to exercise
    # the crash-during-the-action path its test is named for.
    kwargs["result_connection"].send({"event": "ready", "baseline_rss_bytes": 0})
    os.kill(os.getpid(), signal.SIGABRT)


def _native_prelaunch_abort_worker(**_kwargs) -> None:
    os.kill(os.getpid(), signal.SIGABRT)


def _manifest() -> FormalProtocolManifest:
    return FormalProtocolManifest(
        protocol_id="unit-formal",
        protocol_revision="1",
        code_commit="abc",
        workload_contracts=[
            WorkloadContract(
                contract_id="s1",
                regime="S",
                system_count=1,
                rhs_count=1,
                target_tolerance=1e-8,
                coverage_threshold=1.0,
                admissible_solvers=["gmres"],
                admissible_preconditioners=["none"],
                available_backends=["scipy"],
                proposal_budget=2,
                trusted_execution_budget=2,
            )
        ],
        population=[
            ProvenanceBlock(
                workload_id="w1",
                source_kind="generated",
                matrix_sha256="a" * 64,
                rhs_generator_sha256="b" * 64,
                split="formal_evaluation",
                family_id="f1",
            )
        ],
        arms=[
            ArmSpec(
                arm_id="one_shot",
                research_question="RQ1",
                controller="llm_one_shot",
                horizon=1,
                seed=0,
            )
        ],
        required_gate_ids=["population_frozen"],
        analysis_revision="1",
        seed_registry=[0],
        environment_artifact="env.json",
    )


def _v6_calibration_requirements() -> dict:
    return {
        "search_overhead_estimates_sec": {
            "provider_latency_p10": 0.5,
            "next_execution_overhead_p10": 0.1,
        },
        "incumbent_replacement_margin": {
            "status": "candidate",
            "absolute_improvement_sec": 0.002,
            "relative_improvement_fraction": 0.1,
        },
        "memory_contract_scope": "incremental_numerical_rss",
        "time_contract_scope": "numerical_lifecycle",
    }


def test_manifest_hash_binding_and_release_gate() -> None:
    manifest = bind_manifest(_manifest())
    assert verify_manifest(manifest)
    ready, failures = evaluate_release_gate(
        manifest,
        [GateCheck(check_id="population_frozen", description="frozen", status="pass", evidence_artifacts=["p.json"])],
    )
    assert ready is True
    assert failures == []


def test_arm_order_permutation_is_replayable_and_seed_bound() -> None:
    arms = ["a", "b", "c", "d", "e", "f", "g"]
    first = _deterministic_arm_order(arms, campaign_id="campaign", seed=3)
    replay = _deterministic_arm_order(arms, campaign_id="campaign", seed=3)
    different_seed = _deterministic_arm_order(arms, campaign_id="campaign", seed=4)

    assert first == replay
    assert set(first) == set(arms)
    assert first != different_seed


def test_campaign_plan_is_hash_bound_and_draft_fails_closed(tmp_path) -> None:
    workload = FormalWorkload(
        workload_id="private-plan-workload",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-plan",
            status="draft",
            purpose="development_pilot",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="scripted-integrity"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
        )
    )
    assert verify_campaign_plan(plan)
    assert plan.failure_penalty_sec == 180.0
    assert plan.bootstrap_samples == 10000
    assert plan.analysis_seed == 20260810
    assert plan.retiming_repeats is None
    path = tmp_path / "plan.json"
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        load_campaign_plan(path)
    assert load_campaign_plan(path, require_frozen=False).plan_id == "unit-plan"


def test_preflight_secret_scan_detects_key_without_exposing_value(tmp_path) -> None:
    safe = tmp_path / "safe.md"
    safe.write_text('export MINIMAX_IO_API_KEY="replace-with-your-key"\n', encoding="utf-8")
    assert _secret_paths(tmp_path) == []
    leaked = tmp_path / "leaked.txt"
    leaked.write_text("sk-" + "cp-" + "abcdefghijklmnop\n", encoding="utf-8")
    assert _secret_paths(tmp_path) == ["leaked.txt"]


def test_failure_classifier_preserves_memory_contract_reason() -> None:
    trace = ExecutionTrace(
        trace_id="memory-contract",
        case_id="memory-contract-case",
        workflow_id="scipy_gmres_none",
        status="completed",
        convergence_reason="converged",
    )
    from agentic_solver.schemas import ValidationResult

    validation = ValidationResult(
        trace_id=trace.trace_id,
        accepted=False,
        validator_status="rejected",
        true_residual_ok=True,
        finite_solution_ok=True,
        method_assumptions_ok=True,
        timeout_ok=True,
        memory_ok=False,
        reasons=["peak_rss_contract_exceeded:200>100"],
    )
    assert classify_failure(trace, validation).primary_failure == "memory_limit_exceeded"


def test_frozen_campaign_preflight_rejects_placeholders_and_missing_pricing() -> None:
    workload = FormalWorkload(
        workload_id="private-plan-workload",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-placeholder-plan",
            status="frozen",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="minimax", model_id="MiniMax-M2.7"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="TODO-freeze-analysis",
        )
    )
    blockers = audit_frozen_campaign_plan(plan)
    assert "provider_pricing_not_frozen" in blockers
    assert any(item.startswith("unresolved_placeholder:") for item in blockers)


def test_frozen_minimax_plan_accepts_bound_low_temperature_but_not_zero() -> None:
    workload = FormalWorkload(
        workload_id="private-temperature-workload",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    def plan_at(temperature: float) -> FormalCampaignPlan:
        return bind_campaign_plan(
            FormalCampaignPlan(
                plan_id=f"unit-temperature-{temperature}",
                status="frozen",
                purpose="formal_evaluation",
                protocol_sha256="a" * 64,
                provider=FormalProviderPlan(
                    provider="minimax",
                    model_id="MiniMax-M2.7",
                    temperature=temperature,
                    input_price_per_million_usd=0.3,
                    output_price_per_million_usd=1.2,
                    pricing_source="unit-test",
                ),
                workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
                seeds=[0, 1],
                analysis_revision="unit",
            )
        )

    assert "invalid_minimax_temperature" not in audit_frozen_campaign_plan(plan_at(0.01))
    assert "invalid_minimax_temperature" in audit_frozen_campaign_plan(plan_at(0.0))


def test_frozen_campaign_preflight_rejects_inconsistent_timeout_hierarchy() -> None:
    workload = FormalWorkload(
        workload_id="private-timeout-workload",
        contract=_s_contract().model_copy(
            update={
                "workload_deadline_sec": 10.0,
                "per_action_timeout_sec": 11.0,
            }
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-timeout-plan",
            status="frozen",
            purpose="development_pilot",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(
                provider="scripted",
                model_id="scripted-timeout",
                timeout_sec=12.0,
            ),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            worker_timeout_sec=9.0,
            seeds=[0],
            analysis_revision="unit",
        )
    )
    blockers = audit_frozen_campaign_plan(plan)
    assert "workload_0:worker_timeout_must_exceed_workload_deadline" in blockers
    assert "workload_0:provider_timeout_exceeds_workload_deadline" in blockers
    assert "workload_0:action_timeout_exceeds_workload_deadline" in blockers


def test_numerical_worker_deadline_does_not_include_provider_or_outer_worker() -> None:
    workload = FormalWorkload(
        workload_id="private-numerical-timeout-workload",
        contract=_s_contract().model_copy(
            update={
                "workload_deadline_sec": 10.0,
                "workload_deadline_scope": "trusted_numerical_worker",
                "per_action_timeout_sec": 9.0,
            }
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-numerical-timeout-plan",
            status="frozen",
            purpose="development_pilot",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(
                provider="scripted",
                model_id="scripted-timeout",
                timeout_sec=12.0,
            ),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            worker_timeout_sec=9.0,
            seeds=[0],
            analysis_revision="unit",
        )
    )

    blockers = audit_frozen_campaign_plan(plan)
    assert "workload_0:worker_timeout_must_exceed_workload_deadline" not in blockers
    assert "workload_0:provider_timeout_exceeds_workload_deadline" not in blockers
    assert "workload_0:action_timeout_exceeds_workload_deadline" not in blockers
    assert _timeouts_valid(plan)


def test_campaign_cost_estimator_counts_provider_and_control_work() -> None:
    workload = FormalWorkload(
        workload_id="private-plan-workload",
        contract=_s_contract(proposal_budget=4, execution_budget=4),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-cost-plan",
            status="draft",
            purpose="development_pilot",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(
                provider="minimax",
                model_id="MiniMax-M2.7",
                max_completion_tokens=1000,
                input_price_per_million_usd=1.0,
                output_price_per_million_usd=2.0,
                pricing_source="unit-test",
            ),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            horizon=4,
            seeds=[0, 1],
            analysis_revision="unit",
        )
    )
    estimate = estimate_campaign_cost(plan)
    # These counts are a function of best_of_n_width, which contribution C1
    # fixes at 3. They moved when the width did; the shape of the estimate is
    # what the test guards, not the particular integers.
    assert estimate["assigned_upper_bounds"]["provider_calls"] == 24
    assert estimate["assigned_upper_bounds"]["trusted_execution_opportunities"] == 38
    assert estimate["provider_usage_accounting"] == "observed_provider_usage_only"


def test_ledger_conserves_proposal_provider_and_execution_costs() -> None:
    ledger = FormalRunLedger(run_id="r1", protocol_sha256="c" * 64, workload_id="w1", contract_id="s1", arm_id="a")
    ledger.charge_proposal(
        ProposalCharge(
            proposal_index=0,
            policy_sha256="e" * 64,
            proposed_action_sha256s=["d" * 64],
            parse_status="valid",
            legality_status="legal",
            provider_latency_sec=0.2,
            input_tokens=10,
            output_tokens=5,
            provider_cost_usd=0.01,
            terminal_outcome="authorized",
        )
    )
    ledger.charge_execution(
        ExecutionCharge(
            execution_index=0,
            action_sha256="d" * 64,
            source_proposal_index=0,
            setup_time_sec=0.1,
            solve_time_sec=0.3,
            verify_time_sec=0.1,
            peak_rss_bytes=100,
            true_relative_residual=1e-9,
            accepted=True,
        )
    )
    record = ledger.finalize(
        terminal_outcome="accepted",
        workload_wall_time_sec=0.6,
        time_to_first_verified_solution_sec=0.55,
    )
    assert record.physical_cost.provider_cost_usd == 0.01
    assert record.physical_cost.input_tokens == 10
    assert record.physical_cost.trusted_execution_wall_time_sec == 0.5
    assert record.physical_cost.time_to_first_verified_solution_sec == 0.55
    with pytest.raises(ValueError, match="cannot exceed workload wall time"):
        ledger.finalize(
            terminal_outcome="accepted",
            workload_wall_time_sec=0.6,
            time_to_first_verified_solution_sec=0.7,
        )


def test_ledger_does_not_claim_complete_provider_pricing_without_a_proposal() -> None:
    ledger = FormalRunLedger(
        run_id="no-proposal",
        protocol_sha256="c" * 64,
        workload_id="private-workload",
        contract_id="s1",
        arm_id="one_shot",
    )
    record = ledger.finalize(terminal_outcome="workload_deadline_exceeded", workload_wall_time_sec=0.0)
    assert not record.physical_cost.provider_pricing_complete


def test_ledger_rejects_false_execution_with_success_failure_label() -> None:
    ledger = FormalRunLedger(
        run_id="rejected-label",
        protocol_sha256="c" * 64,
        workload_id="w1",
        contract_id="s1",
        arm_id="a",
    )
    ledger.charge_proposal(
        ProposalCharge(
            proposal_index=0,
            policy_sha256="e" * 64,
            proposed_action_sha256s=["d" * 64],
            parse_status="valid",
            legality_status="legal",
            terminal_outcome="authorized",
        )
    )

    for invalid_label in (None, "none", "accepted"):
        with pytest.raises(ValueError, match="real failure label"):
            ledger.charge_execution(
                ExecutionCharge(
                    execution_index=0,
                    action_sha256="d" * 64,
                    source_proposal_index=0,
                    accepted=False,
                    failure_label=invalid_label,
                )
            )


def test_f2_payloads_share_parent_schema_and_balanced_structure() -> None:
    public = {
        "accepted": False,
        "failure_label": "nonconvergence",
        "true_relative_residual": 1.2,
        "residual_ratio_to_target": 1.2e8,
        "setup_time_sec": 0.1,
        "solve_time_sec": 0.2,
        "verify_time_sec": 0.01,
        "peak_rss_bytes": 100,
    }
    placebo = {**public, "failure_label": "timeout", "source_sha256": "e" * 64}
    payloads = [
        build_feedback_payload(
            arm="none",
            parent_artifact_sha256="a",
            parent_action_sha256="p",
            parent_outcome_sha256="o",
            public_result=public,
        ),
        build_feedback_payload(
            arm="scalar",
            parent_artifact_sha256="a",
            parent_action_sha256="p",
            parent_outcome_sha256="o",
            public_result=public,
        ),
        build_feedback_payload(
            arm="structured",
            parent_artifact_sha256="a",
            parent_action_sha256="p",
            parent_outcome_sha256="o",
            public_result=public,
        ),
        build_feedback_payload(
            arm="placebo_structured",
            parent_artifact_sha256="a",
            parent_action_sha256="p",
            parent_outcome_sha256="o",
            public_result=public,
            placebo_result=placebo,
        ),
    ]
    assert validate_feedback_balance(payloads) == []
    structured = next(payload for payload in payloads if payload.arm == "structured")
    scalar = next(payload for payload in payloads if payload.arm == "scalar")
    placebo_structured = next(payload for payload in payloads if payload.arm == "placebo_structured")
    assert scalar.payload == {
        "accepted": False,
        "true_relative_residual": pytest.approx(1.2),
        "achieved_coverage": None,
        "runtime_sec": pytest.approx(0.31),
        "peak_rss_bytes": 100,
    }
    assert "failure_label" not in scalar.payload
    assert structured.serialized_length == placebo_structured.serialized_length
    assert structured.payload["failure_label"].strip() == "nonconvergence"
    assert placebo_structured.payload["failure_label"].strip() == "timeout"


def test_public_card_exposes_identity_free_parameter_and_sequence_capabilities() -> None:
    cases = [materialize_case(list_smoke_suite()[0]) for _ in range(2)]
    profiles = [profile_matrix(case) for case in cases]
    summary = build_public_workload_summary(cases, profiles)
    assert summary["identical_operator_transition_count"] == 1
    assert summary["changed_operator_transition_count"] == 0
    card = project_workload_card(
        profile=profiles[0],
        contract=_s_contract().model_copy(update={"provider_cost_budget_usd": 0.25}),
        remaining_proposals=2,
        remaining_executions=2,
        remaining_provider_cost_budget_usd=0.25,
        workload_summary=summary,
    )
    assert card.schema_version == "formal-card-v12"
    assert len(card.projection_schema_sha256) == 64
    assert card.optimization_objective == "feasibility_then_minimize_deployment_time"
    assert card.deployment_cost_terms == [
        "preprocess_time_sec",
        "setup_time_sec",
        "solve_time_sec",
    ]
    assert card.verification_cost_terms == ["verify_time_sec"]
    assert card.numerical_lifecycle_cost_terms == [
        "preprocess_time_sec",
        "setup_time_sec",
        "solve_time_sec",
        "verify_time_sec",
    ]
    assert card.remaining_provider_cost_budget_usd == pytest.approx(0.25)
    assert card.available_backends == ["scipy"]
    assert ["cg", "jacobi"] in card.action_capabilities["solver_preconditioner_pairs"]
    assert card.action_capabilities["preconditioner_options"]["ilu_k"]["level_of_fill"]["maximum"] == 8
    drop_rule = card.action_capabilities["preconditioner_options"]["ilu"]["drop_rule"]
    assert drop_rule["format"] == "comma-separated nonempty subset"
    assert drop_rule["example"] == "basic,area"
    assert card.workload_summary["member_count"] == 2
    assert_identity_free(card.model_dump(mode="json"))


def test_formal_prompt_states_feasibility_first_parameter_tuning_objective() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )

    system = formal_messages(card)[0].content

    assert "Optimize lexicographically" in system
    assert "minimize deployment time" in system
    assert "verifier time is reported separately" in system.lower()
    assert "legal nonduplicate parameter or lifecycle revision" in system
    assert "residual smaller than the target" in system
    assert "action_space" in system and "workload_state" in system
    assert "do not STOP before making a first executable attempt" in system
    assert "restart field is required for every action" in system
    assert "without an exhaustive narration" in system
    assert "plain JSON object" in system
    assert "action_capabilities" not in system and "workload_summary" not in system


def test_formal_action_tool_discriminates_action_from_stop() -> None:
    schema = formal_action_tool()["input_schema"]

    assert set(schema) == {"oneOf"}
    action_branches = [
        branch
        for branch in schema["oneOf"]
        if branch["properties"]["kind"]["enum"] == ["action"]
    ]
    stop_branch = next(
        branch
        for branch in schema["oneOf"]
        if branch["properties"]["kind"]["enum"] == ["stop"]
    )
    assert len(action_branches) == 5
    ilu_branch = next(
        branch
        for branch in action_branches
        if branch["properties"]["preconditioner"]["enum"] == ["ilu"]
    )
    assert "cg" not in ilu_branch["properties"]["solver"]["enum"]
    assert ilu_branch["properties"]["relax"]["minimum"] == 1
    assert ilu_branch["properties"]["drop_tol"]["minimum"] == pytest.approx(1e-12)
    none_branch = next(
        branch
        for branch in action_branches
        if branch["properties"]["preconditioner"]["enum"] == ["none"]
    )
    assert "drop_tol" not in none_branch["properties"]
    assert "preconditioner_options" not in none_branch["properties"]
    assert stop_branch["properties"]["kind"]["enum"] == ["stop"]
    assert stop_branch["required"] == ["kind"]


def test_formal_action_tool_is_narrowed_to_public_workload_capabilities() -> None:
    tool = formal_action_tool(
        {
            "solver_preconditioner_pairs": [["cg", "none"], ["gmres", "ilu"]],
            "lifecycle": {
                "initial_guess": ["zero"],
                "setup_operation": ["build", "rebuild"],
            },
        }
    )
    action_branches = tool["input_schema"]["oneOf"][:-1]

    assert len(action_branches) == 2
    declared_pairs = {
        (solver, branch["properties"]["preconditioner"]["enum"][0])
        for branch in action_branches
        for solver in branch["properties"]["solver"]["enum"]
    }
    assert declared_pairs == {("cg", "none"), ("gmres", "ilu")}
    assert all(
        branch["properties"]["initial_guess"]["enum"] == ["zero"]
        for branch in action_branches
    )


def test_formal_action_tool_does_not_widen_an_empty_lifecycle_space() -> None:
    tool = formal_action_tool(
        {
            "solver_preconditioner_pairs": [["gmres", "none"]],
            "lifecycle": {"initial_guess": [], "setup_operation": []},
        }
    )

    assert tool["input_schema"]["oneOf"] == [
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["stop"]}},
            "required": ["kind"],
            "additionalProperties": False,
        }
    ]


def test_chat_proposer_configures_workload_conditioned_tool_before_provider_call() -> None:
    class RecordingClient:
        configured_tool = None

        def configure_response_tool(self, tool):
            self.configured_tool = tool

        def create_chat_completion(self, _messages):
            return SimpleNamespace(
                content='{"kind":"stop","action":null,"lifecycle":null}',
                trace=ProviderCallTrace(
                    provider="unit-provider",
                    model="unit-model",
                    endpoint="unit-endpoint",
                    status="success",
                ),
            )

    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )
    client = RecordingClient()

    result = ChatFormalProposer(client=client).propose(card)

    assert result.status == "parsed"
    assert client.configured_tool is not None
    exposed_pairs = {
        (solver, branch["properties"]["preconditioner"]["enum"][0])
        for branch in client.configured_tool["input_schema"]["oneOf"][:-1]
        for solver in branch["properties"]["solver"]["enum"]
    }
    assert exposed_pairs == {
        tuple(pair) for pair in card.action_capabilities["solver_preconditioner_pairs"]
    }


def test_flat_formal_tool_input_projects_without_type_coercion() -> None:
    flat = {
        "kind": "action",
        "solver": "gmres",
        "preconditioner": "ilu",
        "backend": "scipy",
        "scaling": "row",
        "restart": 60,
        "maxiter": 1000,
        "tolerance_hint": 1e-8,
        "initial_guess": "zero",
        "setup_operation": "build",
        "drop_tol": 1e-4,
        "fill_factor": 10.0,
        "drop_rule": "basic,area",
        "permc_spec": "COLAMD",
    }

    projected = project_formal_tool_input(flat)

    assert projected["kind"] == "action"
    assert projected["action"]["solver"] == "gmres"
    assert projected["action"]["preconditioner_options"] == {
        "drop_rule": "basic,area",
        "drop_tol": 1e-4,
        "fill_factor": 10.0,
        "permc_spec": "COLAMD",
    }
    assert projected["lifecycle"] == {
        "initial_guess": "zero",
        "setup_operation": "build",
    }
    assert project_formal_tool_input({"kind": "stop"}) == {
        "kind": "stop",
        "action": None,
        "lifecycle": None,
    }
    with pytest.raises(ValueError, match="unknown"):
        project_formal_tool_input({**flat, "hidden_repair": True})


def test_flat_formal_tool_input_canonicalizes_only_declared_numeric_scalars() -> None:
    flat = {
        "kind": "action",
        "solver": "gmres",
        "preconditioner": "ilu",
        "backend": "scipy",
        "scaling": "row",
        "restart": "60",
        "maxiter": "1000",
        "tolerance_hint": "1e-8",
        "initial_guess": "zero",
        "setup_operation": "build",
        "drop_tol": "0.0001",
        "fill_factor": "10.0",
        "panel_size": "20",
    }

    projected = project_formal_tool_input(flat)
    proposal = FormalActionProposal.model_validate(projected, strict=True)

    assert proposal.action is not None
    assert proposal.action.restart == 60
    assert proposal.action.maxiter == 1000
    assert proposal.action.tolerance_hint == pytest.approx(1e-8)
    assert proposal.action.preconditioner_options.drop_tol == pytest.approx(1e-4)
    assert proposal.action.preconditioner_options.fill_factor == pytest.approx(10.0)
    assert proposal.action.preconditioner_options.panel_size == 20
    for invalid in ("NaN", "inf", "1_000", "10ms", " 10", "01"):
        with pytest.raises(ValueError):
            project_formal_tool_input({**flat, "maxiter": invalid})
    with pytest.raises(ValueError, match="boolean"):
        project_formal_tool_input({**flat, "maxiter": True})


def test_formal_parser_rejects_implicit_numeric_string_coercion() -> None:
    payload = json.loads(_action_json())
    payload["action"]["maxiter"] = "1000"

    result = parse_formal_proposal(json.dumps(payload))

    assert result.status == "malformed"
    assert result.proposal is None


def test_public_action_space_filters_deterministically_illegal_matrix_pairs() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="nonsymmetric-zero-diagonal",
            generator="zero_diagonal_nonsingular",
            params={"n": 20},
        )
    )
    profile = profile_matrix(case)
    card = project_workload_card(
        profile=profile,
        constraint_profiles=[profile],
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )
    pairs = {tuple(item) for item in card.action_capabilities["solver_preconditioner_pairs"]}
    assert all(solver not in {"cg", "minres"} for solver, _ in pairs)
    assert all(preconditioner != "jacobi" for _, preconditioner in pairs)
    assert "cg|none" in card.action_capabilities["filtered_pair_reasons"]
    assert "gmres|jacobi" in card.action_capabilities["filtered_pair_reasons"]


def test_seeded_random_legal_control_varies_typed_parameters_and_backend() -> None:
    case = materialize_case(list_smoke_suite()[0])
    profile = profile_matrix(case)
    card = project_workload_card(
        profile=profile,
        constraint_profiles=[profile],
        contract=_s_contract(),
        remaining_proposals=16,
        remaining_executions=16,
    )
    proposer = RandomLegalProposer(seed=17)
    proposals = [proposer.propose(card).proposal for _ in range(16)]
    assert all(proposal is not None and proposal.action is not None for proposal in proposals)
    hashes = {formal_proposal_sha256(proposal) for proposal in proposals if proposal is not None}
    assert len(hashes) > 1
    for proposal in proposals:
        assert proposal is not None and proposal.action is not None
        if proposal.action.preconditioner == "pyamg_sa":
            assert proposal.action.backend == "scipy_pyamg"


def test_compact_decision_state_is_identity_free_and_smaller_than_full_card() -> None:
    case = materialize_case(list_smoke_suite()[0])
    history = [
        {
            "action": {
                "solver": "gmres",
                "preconditioner": "ilu",
                "backend": "scipy",
                "restart": 20,
                "maxiter": 500,
                "preconditioner_options": {"drop_tol": 1e-4, "fill_factor": 10.0},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
            "accepted": True,
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.001,
                "setup_time_sec": 0.02,
                "solve_time_sec": 0.03,
                "verify_time_sec": 0.002,
                "peak_rss_bytes": 1000,
                "matvec_count": 15,
                "fill_ratio": 4.0,
            },
        }
    ]
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
        public_history=history,
    )
    compact = compact_prompt_payload(card)
    assert_identity_free(compact)
    assert compact["verified_incumbent"]["observed_deployment_time_sec"] == pytest.approx(0.051)
    assert compact["schema_version"] == "formal-decision-state-v4"
    search_state = compact["atsolver_memory"]["branch_frontier"]
    assert search_state["mode"] == "feasible_cost_search"
    assert search_state["tried_legal_pairs"] == ["gmres|ilu"]
    assert "cg|jacobi" in search_state["untried_legal_pairs"]
    assert search_state["pair_evidence"]["gmres|ilu"]["accepted_executions"] == 1
    assert search_state["pair_evidence"]["gmres|ilu"]["distinct_local_configurations"] == 1
    assert "recommended_action" not in json.dumps(search_state, sort_keys=True)
    assert compact["search_economics"]["stopping_rule"] == "fixed_horizon"
    assert compact["search_economics"]["continuation_rule"] == (
        "continue_until_STOP_or_budget_after_legal_nonduplicate_revision_search"
    )
    assert "optimistic_continuation_test" not in compact["search_economics"]
    assert "cg|jacobi" in compact["action_space"]["legal_solver_preconditioner_pairs"]
    assert "filtered_pair_reasons" not in compact["action_space"]
    assert compact["action_space"]["options"]["ilu"]["fill_factor_range"] == [1.0, 50.0]
    assert compact["action_space"]["options"]["ilu"]["drop_rule"]["example"] == "basic,area"
    flat_example = compact["output_contract"]["action_example_ilu"]
    assert flat_example["drop_rule"] == "basic,area"
    assert flat_example["initial_guess"] == "zero"
    assert "action" not in flat_example and "lifecycle" not in flat_example
    assert flat_example["setup_operation"] == "build"
    assert len(json.dumps(compact, sort_keys=True, separators=(",", ":"))) < len(card.model_dump_json())


def test_retrieval_is_an_independent_read_only_prompt_channel() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
        retrieved_experience=[{"experience_card_id": "advisory-card"}],
    )

    memory = card.memory_state.model_dump(mode="json")
    compact = compact_prompt_payload(card)
    assert "retrieved_experience" not in memory
    assert card.retrieval_context.mode == "compatible_read_only"
    assert card.retrieval_context.cards == [
        {"experience_card_id": "advisory-card"}
    ]
    assert compact["retrieval_context"] == {
        "schema_version": "atsolver-public-retrieval-context-v1",
        "mode": "compatible_read_only",
        "cards": [{"experience_card_id": "advisory-card"}],
    }
    assert "retrieval_context" not in compact["atsolver_memory"]

    no_rag = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )
    assert no_rag.retrieval_context.mode == "disabled"
    assert no_rag.retrieval_context.cards == []


def test_compact_decision_state_never_treats_incomplete_timing_as_zero_cost() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
        public_history=[
            {
                "accepted": True,
                "feedback": {
                    "accepted": True,
                    "preprocess_time_sec": 0.001,
                    "setup_time_sec": 0.002,
                    "solve_time_sec": None,
                    "verify_time_sec": 0.001,
                },
            }
        ],
    )
    compact = compact_prompt_payload(card)
    assert compact["verified_incumbent"] is None
    assert compact["search_economics"]["verified_incumbent_numerical_cost_sec"] is None


def test_package_default_and_explicit_scipy_anchor_are_sparse_direct() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract().model_copy(update={"allow_direct": True}),
        remaining_proposals=1,
        remaining_executions=1,
    )
    for proposer in (PackageDefaultProposer(), SciPySparseDirectDefaultProposer()):
        proposed = proposer.propose(card)
        assert proposed.status == "parsed"
        assert proposed.proposal is not None and proposed.proposal.action is not None
        assert proposed.proposal.action.solver == "direct"
        assert proposed.proposal.action.preconditioner == "none"
        assert proposed.proposal.action.restart is None
        assert proposed.proposal.action.maxiter is None


def test_public_card_and_package_default_share_effective_metadata_constraints() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="metadata_blocks_direct_publicly",
            generator="poisson_2d",
            params={"n": 4, "metadata": {"allow_direct": False}},
        )
    )
    contract = _s_contract().model_copy(update={"allow_direct": True})
    card = project_workload_card(
        profile=profile_matrix(case),
        constraint_metadata=[case.metadata],
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
    )
    assert card.allow_direct is False
    assert "direct" not in card.available_solvers
    assert all(pair[0] != "direct" for pair in card.action_capabilities["solver_preconditioner_pairs"])
    assert "metadata_disallows_direct_solver" not in card.action_capabilities["pre_execution_blockers"]
    assert "metadata_disallows_direct_solver" in card.action_capabilities["filtered_pair_reasons"]["direct|none"]

    proposed = PackageDefaultProposer().propose(card)
    assert proposed.status == "not_applicable"
    assert proposed.proposal is None
    assert proposed.proposal_origin == "deterministic_control"


def test_package_default_inapplicability_is_not_an_illegal_or_failed_execution() -> None:
    spec = BenchmarkCaseSpec(
        case_id="metadata_blocks_direct_runtime",
        generator="poisson_2d",
        params={"n": 4, "metadata": {"allow_direct": False}},
    )
    workload = FormalWorkload(
        workload_id="metadata-blocks-package-default",
        contract=_s_contract(proposal_budget=1, execution_budget=1).model_copy(
            update={"allow_direct": True}
        ),
        case_specs=[spec],
        rhs_seeds=[0],
    )
    result = run_formal_workload(
        run_id="package-default-not-applicable",
        protocol_sha256="a" * 64,
        arm_id="package_default",
        workload=workload,
        proposer=PackageDefaultProposer(),
        epsilon_b=1e-15,
    )
    assert result.satisfied is False
    assert result.run.terminal_outcome == "not_applicable"
    assert result.run.proposals == []
    assert result.run.executions == []
    assert result.public_cards[0].allow_direct is False
    assert result.terminal_feedback["failure_label"] == "not_applicable"


def test_anchored_search_charges_fixed_gmres_no_pc_before_any_delegate_proposal() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(proposal_budget=4, execution_budget=4),
        remaining_proposals=4,
        remaining_executions=4,
    )
    delegate = ScriptedFormalProposer(responses=[_action_json(solver="cg")])
    proposer = AnchoredCostAwareProposer(delegate=delegate)

    first = proposer.propose(card)

    assert first.status == "parsed"
    assert first.proposal_origin == "deterministic_anchor"
    assert first.proposal is not None
    assert first.proposal.action is not None
    assert first.proposal.action.solver == "gmres"
    assert first.proposal.action.preconditioner == "none"
    assert delegate.index == 0


def test_anchored_search_stops_before_live_call_when_savings_cannot_amortize() -> None:
    case = materialize_case(list_smoke_suite()[0])
    contract = _s_contract(proposal_budget=4, execution_budget=4).model_copy(
        update={
            "deployment_repetitions": 2,
            "search_stopping_rule": "estimated_amortized_cost",
            "next_provider_overhead_estimate_sec": 0.5,
            "next_execution_overhead_estimate_sec": 0.1,
        }
    )
    history = [
        {
            "accepted": True,
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.01,
                "setup_time_sec": 0.02,
                "solve_time_sec": 0.03,
                "verify_time_sec": 0.01,
            },
        }
    ]
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=3,
        remaining_executions=3,
        public_history=history,
    )
    delegate = ScriptedFormalProposer(responses=[_action_json(solver="cg")])
    proposer = AnchoredCostAwareProposer(delegate=delegate, index=1)

    stopped = proposer.propose(card)

    assert stopped.proposal_origin == "deterministic_control"
    assert stopped.proposal is not None and stopped.proposal.kind == "stop"
    assert delegate.index == 0


def test_failed_anchor_exposes_feedback_and_delegates_repair() -> None:
    case = materialize_case(list_smoke_suite()[0])
    history = [
        {
            "accepted": False,
            "feedback": {
                "accepted": False,
                "failure_label": "residual_above_tolerance",
            },
        }
    ]
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(proposal_budget=4, execution_budget=4).model_copy(
            update={"search_stopping_rule": "estimated_amortized_cost"}
        ),
        remaining_proposals=3,
        remaining_executions=3,
        public_history=history,
    )
    delegate = ScriptedFormalProposer(responses=[_action_json(solver="cg")])
    proposer = AnchoredCostAwareProposer(delegate=delegate, index=1)

    repair = proposer.propose(card)

    assert repair.proposal_origin == "scripted"
    assert repair.proposal is not None and repair.proposal.kind == "action"
    assert delegate.index == 1


def test_incremental_memory_contract_does_not_charge_interpreter_baseline() -> None:
    outcome = _TrustedActionOutcome(
        accepted=True,
        preprocess_time_sec=0.001,
        setup_time_sec=0.002,
        solve_time_sec=0.003,
        verify_time_sec=0.001,
        peak_rss_bytes=120_000_000,
        memory_estimate_bytes=4_000_000,
        matvec_count=2,
        preconditioner_apply_count=0,
        factor_nnz=None,
        fill_ratio=None,
        worst_true_relative_residual=1e-10,
        failure_label="none",
        feedback={"accepted": True},
        member_feedback=[{"accepted": True}],
        lifecycle_events=[],
        action_worker_startup_time_sec=0.4,
        action_worker_numerical_time_sec=0.007,
        baseline_rss_bytes=100_000_000,
        incremental_peak_rss_bytes=5_000_000,
    )
    contract = _s_contract().model_copy(
        update={
            "peak_memory_bytes": 10_000_000,
            "memory_contract_scope": "incremental_numerical_rss",
        }
    )

    measured = _apply_action_resource_contract(outcome, contract)

    assert measured.accepted is True
    assert measured.peak_rss_bytes == 120_000_000
    assert measured.incremental_peak_rss_bytes == 5_000_000


def test_numerical_lifecycle_timeout_excludes_worker_startup_but_enforces_action_time() -> None:
    outcome = _TrustedActionOutcome(
        accepted=True,
        preprocess_time_sec=0.01,
        setup_time_sec=0.02,
        solve_time_sec=0.03,
        verify_time_sec=0.01,
        peak_rss_bytes=100_000_000,
        memory_estimate_bytes=1_000_000,
        matvec_count=10,
        preconditioner_apply_count=10,
        factor_nnz=None,
        fill_ratio=None,
        worst_true_relative_residual=1e-10,
        failure_label="none",
        feedback={"accepted": True},
        member_feedback=[{"accepted": True, "failure_label": "none"}],
        lifecycle_events=[
            FormalLifecycleEvent(
                member_index=0,
                matrix_fingerprint_sha256="a" * 64,
                setup_operation="build",
                setup_validity_checked=False,
                initial_guess_used=False,
                source_previous_member_verified=False,
                accepted=True,
                committed_to_sequence=True,
            )
        ],
        action_worker_wall_time_sec=2.07,
        action_worker_startup_time_sec=2.0,
        action_worker_numerical_time_sec=0.07,
        verified_solutions=[object()],
    )
    accepted_contract = _s_contract().model_copy(
        update={"per_action_timeout_sec": 0.1, "time_contract_scope": "numerical_lifecycle"}
    )
    rejected_contract = accepted_contract.model_copy(update={"per_action_timeout_sec": 0.05})

    accepted = _apply_action_resource_contract(outcome, accepted_contract)
    rejected = _apply_action_resource_contract(outcome, rejected_contract)

    assert accepted.accepted is True
    assert rejected.accepted is False
    assert rejected.failure_label == "numerical_lifecycle_timeout"
    assert rejected.member_feedback[0]["accepted"] is False
    assert rejected.member_feedback[0]["failure_label"] == "numerical_lifecycle_timeout"
    assert rejected.lifecycle_events[0].accepted is False
    assert rejected.lifecycle_events[0].committed_to_sequence is False
    assert rejected.verified_solutions == [None]


def test_aggregate_memory_metric_follows_declared_contract_scope() -> None:
    execution = SimpleNamespace(
        incremental_peak_rss_bytes=5_000_000,
        memory_estimate_bytes=3_000_000,
    )
    run = SimpleNamespace(physical_cost=SimpleNamespace(peak_rss_bytes=120_000_000))

    process_value = _contract_memory_observed_bytes(
        contract=_s_contract().model_copy(update={"memory_contract_scope": "process_peak_rss"}),
        run=run,
        executions=[execution],
    )
    incremental_value = _contract_memory_observed_bytes(
        contract=_s_contract().model_copy(update={"memory_contract_scope": "incremental_numerical_rss"}),
        run=run,
        executions=[execution],
    )
    estimated_value = _contract_memory_observed_bytes(
        contract=_s_contract().model_copy(update={"memory_contract_scope": "estimated_numerical_bytes"}),
        run=run,
        executions=[execution],
    )

    assert process_value == 120_000_000
    assert incremental_value == 5_000_000
    assert estimated_value == 3_000_000


@pytest.mark.parametrize(
    "preconditioner,options",
    [
        ("none", {"drop_tol": 1e-4}),
        ("ilu", {"fill_factor": 51.0}),
        ("ilu_k", {"level_of_fill": 2, "permc_spec": "COLAMD"}),
        ("pyamg_sa", {"amg_cycle": "Z"}),
    ],
)
def test_strict_formal_action_schema_rejects_cross_family_or_out_of_range_options(
    preconditioner: str, options: dict
) -> None:
    payload = json.loads(_action_json(solver="gmres", preconditioner=preconditioner))
    payload["action"]["preconditioner_options"] = options
    assert parse_formal_proposal(json.dumps(payload)).status == "malformed"


def test_incumbent_noise_margin_prevents_timing_noise_replacement() -> None:
    assert not _strictly_improves_incumbent(
        candidate_cost=0.099,
        incumbent_cost=0.1,
        min_absolute_improvement_sec=0.002,
        min_relative_improvement=0.0,
    )
    assert _strictly_improves_incumbent(
        candidate_cost=0.09,
        incumbent_cost=0.1,
        min_absolute_improvement_sec=0.002,
        min_relative_improvement=0.05,
    )


def test_formal_controls_only_propose_advertised_structure_compatible_pairs() -> None:
    case = materialize_case(list_smoke_suite()[0])
    profile = profile_matrix(case).model_copy(
        update={"symmetry_error": None, "spd_confidence": "unknown"}
    )
    contract = WorkloadContract(
        contract_id="control-compatibility",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "minres", "gmres"],
        admissible_preconditioners=["none", "jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    card = project_workload_card(
        profile=profile,
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
    )
    for proposer in (ExpertRuleProposer(), RandomLegalProposer(seed=4)):
        proposed = proposer.propose(card)
        assert proposed.status == "parsed"
        assert proposed.proposal is not None and proposed.proposal.action is not None
        assert proposed.proposal.action.solver == "gmres"


def test_standalone_controls_initialize_m_and_rebuild_q_state() -> None:
    case = materialize_case(list_smoke_suite()[0])
    profile = profile_matrix(case)
    base = WorkloadContract(
        contract_id="control-lifecycle",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
    )
    proposer = FixedGmresNoPreconditionerProposer()
    for regime, expected in (("M", "build"), ("Q", "rebuild")):
        contract = base.model_copy(update={"regime": regime})
        card = project_workload_card(
            profile=profile,
            contract=contract,
            remaining_proposals=1,
            remaining_executions=1,
        )
        result = proposer.propose(card)
        assert result.proposal is not None
        assert result.proposal.lifecycle.setup_operation == expected


def test_default_arm_registry_covers_every_research_question() -> None:
    arms = default_formal_arms(model_id="minimax", seeds=[0], horizon=4, temperature=0.01)
    assert {arm.research_question for arm in arms} == {"RQ1", "RQ2_F2", "RQ3_M", "RQ3_Q", "RQ4"}
    assert len(arms) == 45
    controllers = {arm.controller for arm in arms}
    assert {
        "native_setup_per_rhs",
        "native_full_batch",
        "cold_static",
        "warm_start",
        "policy_carryover",
        "carryover_prespecified_rebuild",
        "cross_matrix_setup_reuse",
        "setup_reuse_krylov_recycling",
    } <= controllers
    assert {arm.controller for arm in arms} >= {
        "joint_one_shot",
        "joint_independent_best_of_n",
        "joint_structured",
    }
    controls = {arm.controller: arm for arm in arms if arm.controller in {"package_default", "fixed_gmres_no_pc", "expert_rules", "random_legal_search"}}
    assert set(controls) == {"package_default", "fixed_gmres_no_pc", "expert_rules", "random_legal_search"}
    assert all(arm.model_id is None for arm in controls.values())
    independent = next(arm for arm in arms if arm.controller == "independent_best_of_n")
    state_only = next(arm for arm in arms if arm.controller == "state_only_sequential")
    structured = next(arm for arm in arms if arm.controller == "structured_free_parent_sequential")
    assert all(
        arm.model_id == "minimax" and arm.temperature == pytest.approx(0.01)
        for arm in (independent, state_only, structured)
    )
    assert independent.public_budget_state == "fixed_initial"
    assert independent.history_visibility == "none"
    assert independent.stopping_rule == "fixed_horizon"
    assert state_only.public_budget_state == "dynamic"
    assert state_only.history_visibility == "state_only"
    assert state_only.stopping_rule == "fixed_horizon"
    scalar_only = default_formal_arms(
        model_id="minimax",
        seeds=[0],
        horizon=4,
        temperature=0.01,
        rq1_arms=["scalar_sequential"],
    )
    scalar = next(
        arm for arm in scalar_only if arm.controller == "scalar_feedback_sequential"
    )
    assert scalar.public_budget_state == "dynamic"
    assert scalar.history_visibility == "scalar"
    assert scalar.feedback_arm == "scalar"
    assert scalar.stopping_rule == "fixed_horizon"
    rq3m_controls = {
        arm.controller: arm for arm in arms if arm.research_question == "RQ3_M"
    }
    assert rq3m_controls["model_based_search"].horizon == 4
    assert rq3m_controls["model_based_search"].history_visibility == "scalar"
    assert rq3m_controls["frozen_expert_break_even"].horizon == 4
    assert rq3m_controls["frozen_expert_break_even"].history_visibility == "state_only"
    assert rq3m_controls["supervised_ranker"].horizon == 4
    assert rq3m_controls["supervised_ranker"].history_visibility == "state_only"
    assert rq3m_controls["atsolver"].horizon == 4
    assert rq3m_controls["atsolver"].history_visibility == "structured"
    assert rq3m_controls["one_shot_lifecycle_aware"].horizon == 1
    assert rq3m_controls["one_shot_lifecycle_aware"].history_visibility == "none"
    assert all(
        rq3m_controls[controller].model_id is None
        for controller in {
            "package_default",
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
        }
    )
    assert all(
        rq3m_controls[controller].model_id == "minimax"
        for controller in {"one_shot_lifecycle_aware", "atsolver"}
    )
    joint = [
        arm for arm in arms
        if arm.research_question in {"RQ3_M", "RQ3_Q"} and arm.controller.startswith("joint_")
    ]
    assert len(joint) == 6
    assert all(arm.stopping_rule == "fixed_horizon" for arm in joint)
    assert all(
        arm.horizon == (1 if arm.controller == "joint_one_shot" else 4)
        for arm in joint
    )
    assert all(
        arm.history_visibility == ("structured" if arm.controller == "joint_structured" else "none")
        for arm in joint
    )
    rq3q_package_default = next(
        arm
        for arm in arms
        if arm.research_question == "RQ3_Q" and arm.controller == "package_default"
    )
    assert rq3q_package_default.model_id is None
    assert rq3q_package_default.horizon == 1
    assert rq3q_package_default.comparison_budget_class == "one_step_per_unit_reference"
    assert len({arm.arm_id for arm in arms}) == len(arms)
    appendix_arms = default_formal_arms(
        model_id="minimax",
        seeds=[0],
        horizon=4,
        rq1_arms=[
            "one_shot",
            "independent_best_of_n",
            "state_only_sequential",
            "structured_free_parent",
            "fixed_gmres_no_pc",
            "expert_rules",
            "random_legal_search",
        ],
    )
    assert len({arm.arm_id for arm in appendix_arms}) == len(appendix_arms)
    assert {
        arm.controller
        for arm in appendix_arms
        if arm.controller in {"fixed_gmres_no_pc", "expert_rules", "random_legal_search"}
    } == {"fixed_gmres_no_pc", "expert_rules", "random_legal_search"}


def test_rq3_plan_contracts_can_freeze_one_action_without_search_depth_confound() -> None:
    main_m = _candidate_contract(
        "M", system_count=1, rhs_count=8, proposal_budget=1, execution_budget=1
    )
    pilot_q = _pilot_contract(
        "Q", system_count=5, rhs_count=1, proposal_budget=1, execution_budget=1
    )
    assert (main_m.proposal_budget, main_m.trusted_execution_budget) == (1, 1)
    assert (pilot_q.proposal_budget, pilot_q.trusted_execution_budget) == (1, 1)


def test_readiness_audit_fails_closed_when_frozen_artifacts_are_absent(tmp_path) -> None:
    checks = audit_readiness(tmp_path)
    assert len(checks) == 11
    assert all(check.status == "fail" for check in checks)


def test_frozen_artifact_seal_detects_mutation_and_unresolved_blockers() -> None:
    sealed = seal_artifact({"status": "frozen", "value": 1})
    assert verify_sealed_artifact(sealed)
    assert not verify_sealed_artifact({**sealed, "value": 2})
    with pytest.raises(ValueError, match="unresolved blockers"):
        seal_artifact({"status": "frozen", "freeze_blocker": "teacher approval"})


def test_numeric_fingerprints_are_canonical_across_layout_and_sparse_index_order(tmp_path) -> None:
    from scipy import sparse

    dense = np.asarray([[2.0, 1.0], [0.0, 3.0]])
    csr = sparse.csr_matrix(dense)
    assert sparse_matrix_fingerprint(dense) == sparse_matrix_fingerprint(csr)
    rhs = np.asarray([1.0, 2.0])
    assert numeric_array_fingerprint(rhs) == numeric_array_fingerprint(rhs.astype(np.float32))


def test_formal_memory_contract_uses_measured_peak_rss_not_object_estimate() -> None:
    case = materialize_case(list_smoke_suite()[0])
    profile = profile_matrix(case)
    workflow = WorkflowSpec(
        workflow_id="memory-contract",
        backend="scipy",
        solver="gmres",
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=100,
    )
    trace = ExecutionTrace(
        case_id=case.case_id,
        workflow_id=workflow.workflow_id,
        status="completed",
        total_time_sec=0.01,
        memory_peak_mb=100.0,
        memory_estimate_bytes=1,
    )
    contract = _s_contract().model_copy(update={"peak_memory_bytes": 50 * 1024 * 1024})
    validation = validate_formal_solution(
        A=case.A,
        b=case.b,
        x=np.linalg.solve(case.A.toarray(), case.rhs_vector()),
        workflow=workflow,
        trace=trace,
        profile=profile,
        contract=contract,
        epsilon_b=1e-15,
    )
    assert validation.accepted is False
    assert any(reason.startswith("peak_rss_contract_exceeded") for reason in validation.reasons)


def test_formal_runtime_rejects_action_when_process_peak_rss_exceeds_contract() -> None:
    workload = FormalWorkload(
        workload_id="private-memory-contract",
        contract=_s_contract(proposal_budget=1, execution_budget=1).model_copy(
            update={"peak_memory_bytes": 1}
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    result = run_formal_workload(
        run_id="memory-contract-runtime",
        protocol_sha256="a" * 64,
        arm_id="unit",
        workload=workload,
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
    )
    assert result.satisfied is False
    assert result.run.executions
    assert result.run.executions[0].peak_rss_bytes > 1
    assert result.run.executions[0].accepted is False


def test_population_candidate_materializes_hashes_and_prevents_split_leakage(tmp_path) -> None:
    payload = build_population_candidate(suite="smoke", repo_root=tmp_path)
    assert payload["case_count"] > 0
    assert payload["unique_matrix_count"] > 0
    assert payload["split_leakage"] == []
    assert all(len(row["matrix_sha256"]) == 64 for row in payload["rows"])
    assert all(len(row["rhs_sha256"]) == 64 for row in payload["rows"])
    assert all(row["benchmark_spec"]["case_id"] == row["workload_id"] for row in payload["rows"])
    assert all(row["split"] in {"development", "experience_corpus", "formal_evaluation"} for row in payload["rows"])
    assert payload["external_validity_requirements"]["status"] == "requires_team_freeze"
    unsigned = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    assert payload["candidate_sha256"] == canonical_sha256(unsigned)


def test_pilot_selection_reserves_scale_calibration_and_real_multi_rhs_rows() -> None:
    rows = [
        {
            "workload_id": "formal_calibration__large",
            "nnz": 1000,
            "shape": [500, 500],
            "benchmark_spec": {"params": {"metadata": {}}},
        },
        {
            "workload_id": "multi_rhs__eligible",
            "nnz": 100,
            "shape": [50, 50],
            "benchmark_spec": {"params": {"metadata": {"multiple_rhs": True}}},
        },
        {
            "workload_id": "ordinary_single_rhs",
            "nnz": 2000,
            "shape": [1000, 1000],
            "benchmark_spec": {"params": {"metadata": {}}},
        },
    ]

    assert [row["workload_id"] for row in _calibration_rows(rows, count=1)] == [
        "formal_calibration__large"
    ]
    assert [row["workload_id"] for row in _multi_rhs_rows(rows)] == ["multi_rhs__eligible"]


def test_pilot_parameter_sequence_uses_numeric_physics_order() -> None:
    rows = [
        {
            "workload_id": f"parameter_sweep__c{value}",
            "benchmark_spec": {
                "params": {
                    "convection_strength": float(value),
                    "metadata": {"multiple_rhs": True},
                }
            },
        }
        for value in (10, 12, 2, 8, 14)
    ]

    groups = _sequence_groups(rows, minimum=5)

    assert len(groups) == 1
    assert [
        row["benchmark_spec"]["params"]["convection_strength"] for row in groups[0][1]
    ] == [2.0, 8.0, 10.0, 12.0, 14.0]


def test_formal_q_parameter_sequence_uses_numeric_physics_order() -> None:
    rows = [
        {
            "workload_id": f"multi_rhs_parameter_variants_large__c{value}",
            "benchmark_spec": {"params": {"convection_strength": float(value)}},
        }
        for value in (20, 2, 8)
    ]
    ordered = sorted(
        rows,
        key=lambda row: _q_sequence_order_key(
            "convection_diffusion_2d:formal_q_parameter_sweep_convection_n85", row
        ),
    )

    assert [row["benchmark_spec"]["params"]["convection_strength"] for row in ordered] == [
        2.0,
        8.0,
        20.0,
    ]


def test_formal_m_plan_crosses_base_matrices_with_rhs_count_curve() -> None:
    rows = [
        {
            "workload_id": "multi_rhs__base-a",
            "family_group": "poisson:multi-rhs-a",
            "benchmark_spec_sha256": "1" * 64,
        },
        {
            "workload_id": "multi_rhs_fixture_proxies_large__base-b",
            "family_group": "saddle:multi-rhs-b",
            "benchmark_spec_sha256": "2" * 64,
        },
        {
            "workload_id": "multi_rhs_fixture_proxies__tiny_mm_6",
            "family_group": "fixture:tiny",
            "benchmark_spec_sha256": "3" * 64,
        },
    ]
    specs = {
        row["workload_id"]: list_smoke_suite()[0].model_copy(
            update={"case_id": row["workload_id"]}
        )
        for row in rows
    }

    plans = _m_plans(specs=specs, rows=rows, rhs_counts=[2, 8, 32], base_count=2)

    assert len(plans) == 6
    assert {plan.workload.contract.rhs_count for plan in plans} == {2, 8, 32}
    assert all("tiny_mm_6" not in plan.workload.workload_id for plan in plans)
    assert all(plan.workload.contract.proposal_budget == 1 for plan in plans)

def test_pilot_scale_coverage_requires_dimension_and_nnz_envelopes() -> None:
    rows = [
        {
            "benchmark_spec_sha256": "pilot",
            "split": "development",
            "shape": [70_000, 70_000],
            "nnz": 2_100_000,
        },
        {
            "benchmark_spec_sha256": "evaluation",
            "split": "formal_evaluation",
            "shape": [66_127, 66_127],
            "nnz": 1_990_919,
        },
    ]

    covered = _pilot_scale_coverage(rows, {"pilot"})
    missing = _pilot_scale_coverage(rows, set())

    assert covered["dimension_covered"] is True
    assert covered["nnz_covered"] is True
    assert missing["dimension_covered"] is False
    assert missing["nnz_covered"] is False


def test_generated_evaluation_panel_is_deterministic_and_generator_balanced() -> None:
    rows = []
    for generator_index, generator in enumerate(("poisson_2d", "convection_diffusion_2d", "block_saddle_point")):
        for family_index in range(4):
            index = generator_index * 4 + family_index
            rows.append(
                {
                    "workload_id": f"w-{index:02d}",
                    "family_group": f"{generator}:mechanism-{family_index}",
                    "benchmark_spec_sha256": f"{index:064x}",
                    "benchmark_spec": {"generator": generator},
                }
            )
    first = _family_diverse_generated_panel(rows, limit=6)
    replay = _family_diverse_generated_panel(list(reversed(rows)), limit=6)
    assert [row["workload_id"] for row in first] == [row["workload_id"] for row in replay]
    assert len({row["family_group"] for row in first}) == 6
    assert {
        row["benchmark_spec"]["generator"] for row in first
    } == {"poisson_2d", "convection_diffusion_2d", "block_saddle_point"}


def test_old_submission_candidate_is_excluded_or_fails_new_anchor_requirement() -> None:
    root = Path.cwd()
    population_path = root / "configs/formal_protocol/population_manifest.suitesparse_v2_candidate.json"
    plan_path = root / "configs/formal_protocol/evaluation_campaign_plan.candidate.json"
    selection_path = root / "data/metadata/suitesparse_submission_candidate_manifest_v2.json"
    if not all(path.is_file() for path in (population_path, plan_path, selection_path)):
        # The code-only final-native release intentionally excludes the
        # superseded V2 population and campaign plan.  Keep the assertion
        # deterministic in a clean clone while retaining the legacy audit
        # below for historical worktrees that still materialize both files.
        assert not population_path.exists()
        assert not plan_path.exists()
        return
    payload = audit_benchmark_design(
        population=json.loads(population_path.read_text(encoding="utf-8")),
        plan=load_campaign_plan(plan_path, require_frozen=False),
        suitesparse_selection=json.loads(selection_path.read_text(encoding="utf-8")),
    )
    assert payload["status"] == "fail"
    assert "main_rq1_arm_set_or_order_mismatch" in payload["violations"]
    assert payload["rq1_design"]["baselines"] == [
        "package_default",
        "expert_rules",
        "random_legal_search",
        "one_shot",
        "fixed_gmres_no_pc",
    ]
    assert payload["evaluation_plan"]["external_s_count"] == 43
    assert payload["evaluation_plan"]["rq4_workload_count"] == 20
    assert payload["evaluation_plan"]["m_base_matrix_count"] == 8
    assert payload["evaluation_plan"]["m_rhs_count_distribution"] == {
        2: 8,
        4: 8,
        8: 8,
        16: 8,
        32: 8,
    }
    assert payload["evaluation_plan"]["q_sequence_family_count"] == 6

    q_workloads = [
        item
        for item in load_campaign_plan(plan_path, require_frozen=False).workloads
        if item.workload.contract.regime == "Q"
    ]
    assert all(item.workload.contract.system_count == 6 for item in q_workloads)
    for item in q_workloads:
        dimensions = {
            int(spec.params.get("n", -1))
            for spec in item.workload.case_specs
        }
        assert len(dimensions) == 1


def test_formal_plan_consistency_requires_every_external_evaluation_matrix() -> None:
    included = "1" * 64
    omitted_external = "2" * 64
    workload = FormalWorkload(
        workload_id="private-panel-workload",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=[included],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-panel-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit-model"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={
                "include_all_external": True,
                "external_s_workload_count": 1,
                "generated_s_workload_limit": 24,
                "generated_s_workload_count": 1,
            },
        )
    )
    artifacts = {
        "population_manifest": {
            "rows": [
                {
                    "benchmark_spec_sha256": included,
                    "split": "formal_evaluation",
                    "source_kind": "generated",
                },
                {
                    "benchmark_spec_sha256": omitted_external,
                    "split": "formal_evaluation",
                    "source_kind": "suite_sparse",
                },
            ]
        },
        "contract_grid": {"target_tolerances": [], "recommended_resource_conditions": []},
        "action_registry": {
            "solvers": ["cg", "gmres", "direct"],
            "preconditioners": ["none", "jacobi", "ilu"],
            "backends": ["scipy", "scipy_pyamg"],
        },
        "arm_assignments": {
            "arms": [
                arm.model_dump(mode="json")
                for arm in default_formal_arms(model_id="unit-model", seeds=[0], horizon=4)
            ]
        },
        "verifier_protocol": {
            "tolerance_multiplier": 1.0,
            "original_system_validation": True,
        },
    }
    violations = validate_plan_consistency(plan=plan, artifacts=artifacts)
    assert "evaluation_panel_external_incomplete:1" in violations
    assert "evaluation_panel_generated_count_mismatch" not in violations


def test_population_candidate_binds_explicit_matrix_registry_without_absolute_path() -> None:
    root = Path.cwd()
    registry_path = root / "data/metadata/matrix_registry.submission_frozen_candidate.json"
    if not registry_path.exists():
        pytest.skip("SuiteSparse frozen candidate registry is not materialized")
    payload = build_population_candidate(
        suite="formal_submission_population",
        repo_root=root,
        matrix_registry_path=registry_path,
    )

    assert payload["matrix_registry"]["path"] == "data/metadata/matrix_registry.submission_frozen_candidate.json"
    assert len(payload["matrix_registry"]["sha256"]) == 64
    assert payload["external_validity_summary"]["formal_evaluation_matrix_count"] == 12


def test_population_gate_requires_preregistered_external_evaluation_holdout() -> None:
    benchmark_spec = {
        "case_id": "external_thermal1",
        "generator": "matrix_market",
        "params": {"matrix_id": "example/thermal1"},
    }
    base_row = {
        "workload_id": "external_thermal1",
        "generator": "matrix_market",
        "family_id": "thermal",
        "benchmark_spec": benchmark_spec,
        "benchmark_spec_sha256": canonical_sha256(benchmark_spec),
        "matrix_sha256": "2" * 64,
        "rhs_sha256": "3" * 64,
        "rhs_generator_sha256": "4" * 64,
        "split": "formal_evaluation",
        "split_group": "5" * 64,
        "family_group": "suite_sparse:thermal",
        "shape": [100, 100],
        "nnz": 500,
        "stored_nnz": 500,
        "numerical_nnz": 500,
        "nnz_semantics": "stored_entries; numerical_nnz excludes explicit numerical zeros",
        "rhs_source_kind": "synthetic",
        "rhs_protocol": {
            "source_kind": "synthetic",
            "construction": "ones_vector",
            "seed": None,
            "application_rhs_claim_allowed": False,
        },
        "source_kind": "suite_sparse",
        "source_uri": "ssget://example/thermal1",
        "license_id": "CC-BY-4.0",
    }
    payload = {
        "status": "frozen",
        "case_count": 1,
        "split_counts": {"formal_evaluation": 1},
        "freeze_blockers": [],
        "rows": [base_row],
        "split_leakage": [],
        "external_validity_requirements": {
            "status": "frozen",
            "minimum_formal_evaluation_matrices": 1,
            "minimum_formal_evaluation_families": 1,
            "required_source_kinds": ["suite_sparse"],
        },
    }
    assert _artifact_semantic_violations("population_frozen", payload) == []
    generated_only = {
        **payload,
        "rows": [{**base_row, "source_kind": "generated", "source_uri": None, "license_id": "LicenseRef-Project-Generated"}],
    }
    violations = _artifact_semantic_violations("population_frozen", generated_only)
    assert "external_validity_matrix_shortfall:0<1" in violations
    assert "external_validity_required_source_kind_missing" in violations


def _s_contract(*, proposal_budget: int = 2, execution_budget: int = 2) -> WorkloadContract:
    return WorkloadContract(
        contract_id="formal-s",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres", "direct"],
        admissible_preconditioners=["none", "jacobi", "ilu"],
        available_backends=["scipy", "scipy_pyamg"],
        proposal_budget=proposal_budget,
        trusted_execution_budget=execution_budget,
        allow_direct=False,
    )


def _action_json(*, solver: str = "cg", preconditioner: str = "none") -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": solver,
                "preconditioner": preconditioner,
                "backend": "scipy",
                "scaling": "none",
                "restart": None,
                "maxiter": 500,
                "tolerance_hint": 1e-4,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": "zero", "setup_operation": "build"},
        }
    )


def _action_json_with_lifecycle(
    *,
    solver: str = "cg",
    preconditioner: str = "jacobi",
    initial_guess: str = "zero",
    setup_operation: str = "build",
) -> str:
    payload = json.loads(_action_json(solver=solver, preconditioner=preconditioner))
    payload["lifecycle"] = {"initial_guess": initial_guess, "setup_operation": setup_operation}
    return json.dumps(payload)


def _experience_card(
    *,
    card_id: str,
    source_sha256: str,
    block_sha256: str,
    action: FormalActionProposal,
    n_rows: int = 64,
    nnz: int = 190,
    spd_confidence: str = "high",
    zero_diagonal_count: int = 0,
    target_tolerance: float = 1e-8,
) -> FrozenExperienceCard:
    outcome = {
        "accepted": True,
        "true_relative_residual": target_tolerance / 10.0,
        "achieved_coverage": 1.0,
        "required_coverage": 1.0,
        "preprocess_time_sec": 0.001,
        "setup_time_sec": 0.002,
        "solve_time_sec": 0.003,
        "verify_time_sec": 0.001,
        "peak_rss_bytes": 1_000_000,
    }
    return FrozenExperienceCard(
        card_id=card_id,
        source_provenance_sha256=source_sha256,
        source_provenance_block_sha256=block_sha256,
        source_arm_id="structured_free_parent",
        public_signature={
            "signature_schema_version": "atsolver.public-experience-signature.v1",
            "regime": "S",
            "n_rows": n_rows,
            "n_cols": n_rows,
            "nnz": nnz,
            "spd_confidence": spd_confidence,
            "zero_diagonal_count": zero_diagonal_count,
            "rhs_count": 1,
            "sequence_length": 1,
            "scaling_severity": 1.0,
            "condition_estimate": 10.0,
            "target_tolerance": target_tolerance,
            "coverage_threshold": 1.0,
        },
        verified_action=action,
        verified_outcome=outcome,
        evidence_binding=FrozenExperienceEvidenceBinding(
            source_campaign_sha256=canonical_sha256(
                {"card_id": card_id, "kind": "campaign"}
            ),
            action_sha256=canonical_sha256(action),
            execution_record_sha256=canonical_sha256(
                {"card_id": card_id, "kind": "execution"}
            ),
            verifier_record_sha256=canonical_sha256(outcome),
        ),
    )


def test_public_workload_card_is_identity_free() -> None:
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )
    payload = card.model_dump(mode="json")
    assert_identity_free(payload)
    assert not (FORBIDDEN_PUBLIC_KEYS & set(payload))
    assert "smoke_poisson_2d_n8" not in json.dumps(payload)


def test_generic_provider_exception_is_accounted_as_provider_failure() -> None:
    class RaisingClient:
        provider = "unit-provider"
        model = "unit-model"
        endpoint = "unit-endpoint"

        def create_chat_completion(self, _messages):
            raise RuntimeError("transport failed")

    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )
    result = ChatFormalProposer(client=RaisingClient()).propose(card)
    assert result.status == "provider_failed"
    assert result.provider_trace is not None
    assert result.provider_trace["provider"] == "unit-provider"
    assert result.provider_trace["status"] == "provider_error"
    assert result.provider_trace["latency_sec"] >= 0.0


def test_provider_tool_schema_parse_error_is_accounted_as_malformed() -> None:
    response_sha256 = "b" * 64

    class ToolSchemaParseError(RuntimeError):
        def __init__(self) -> None:
            self.trace = ProviderCallTrace(
                provider="unit-provider",
                model="unit-model",
                endpoint="unit-endpoint",
                status="parse_error",
                http_status=200,
                latency_sec=1.25,
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                provider_cost_usd=0.001,
                response_text_sha256=response_sha256,
                error_type="ValueError",
                error_message="tool input failed the declared schema",
            )
            super().__init__("tool input failed the declared schema")

    class RaisingClient:
        def create_chat_completion(self, _messages):
            raise ToolSchemaParseError()

    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )
    result = ChatFormalProposer(client=RaisingClient()).propose(card)

    assert result.status == "malformed"
    assert result.raw_text_sha256 == response_sha256
    assert result.provider_trace is not None
    assert result.provider_trace["status"] == "parse_error"
    assert result.provider_trace["http_status"] == 200
    assert result.provider_trace["total_tokens"] == 120
    assert result.provider_trace["provider_cost_usd"] == 0.001


def test_provider_authentication_failure_aborts_campaign_infrastructure() -> None:
    class AuthenticationError(RuntimeError):
        def __init__(self) -> None:
            self.trace = ProviderCallTrace(
                provider="unit-provider",
                model="unit-model",
                endpoint="unit-endpoint",
                status="http_error",
                http_status=401,
                error_type="HTTPError",
                error_message="authentication failed",
            )
            super().__init__("authentication failed")

    class RaisingClient:
        def create_chat_completion(self, _messages):
            raise AuthenticationError()

    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )

    with pytest.raises(ProviderInfrastructureError) as exc_info:
        ChatFormalProposer(client=RaisingClient()).propose(card)

    assert exc_info.value.trace.http_status == 401


def test_provider_dns_failure_aborts_campaign_infrastructure() -> None:
    import socket
    import urllib.error

    class DnsError(RuntimeError):
        def __init__(self) -> None:
            self.trace = ProviderCallTrace(
                provider="unit-provider",
                model="unit-model",
                endpoint="https://provider.invalid/v1/chat",
                status="provider_error",
                error_type="URLError",
                error_message="name resolution failed",
            )
            super().__init__("name resolution failed")

    class RaisingClient:
        def create_chat_completion(self, _messages):
            try:
                raise urllib.error.URLError(socket.gaierror(-2, "Name or service not known"))
            except urllib.error.URLError as exc:
                raise DnsError() from exc

    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )

    with pytest.raises(ProviderInfrastructureError):
        ChatFormalProposer(client=RaisingClient()).propose(card)


def test_provider_failure_is_not_misclassified_as_malformed_json() -> None:
    class RaisingClient:
        provider = "unit-provider"
        model = "unit-model"
        endpoint = "unit-endpoint"

        def create_chat_completion(self, _messages):
            raise RuntimeError("transport failed")

    result = run_formal_workload(
        run_id="provider-failure-ledger",
        protocol_sha256="a" * 64,
        arm_id="one-shot",
        workload=FormalWorkload(
            workload_id="private-provider-failure",
            contract=_s_contract(proposal_budget=1, execution_budget=1),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ChatFormalProposer(client=RaisingClient()),
        epsilon_b=1e-30,
    )

    assert result.run.terminal_outcome == "provider_failed"
    assert result.run.proposals[0].parse_status == "not_received"
    assert result.run.proposals[0].terminal_outcome == "provider_failed"
    assert result.run.executions == []


def test_structured_provider_failure_preserves_trusted_state_and_charges_next_call() -> None:
    class RaisingClient:
        provider = "unit-provider"
        model = "unit-model"
        endpoint = "unit-endpoint"

        def create_chat_completion(self, _messages):
            raise RuntimeError("transport failed")

    result = run_formal_workload(
        run_id="structured-provider-failure-ledger",
        protocol_sha256="a" * 64,
        arm_id="structured",
        workload=FormalWorkload(
            workload_id="private-structured-provider-failure",
            contract=_s_contract(proposal_budget=2, execution_budget=1),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ChatFormalProposer(client=RaisingClient()),
        epsilon_b=1e-30,
    )

    assert len(result.run.proposals) == 2
    assert result.run.executions == []
    feedback = result.public_cards[1].public_history[0]["feedback"]
    assert feedback["failure_label"] == "provider_call_failure"
    assert feedback["revision_priority_1"] == "submit_a_new_typed_decision_only_if_budget_remains"
    assert feedback["revision_priority_2"] == "preserve_the_last_trusted_numerical_search_state"


def test_formal_parser_rejects_fallbacks_and_ranked_workflow_ids() -> None:
    invalid = json.loads(_action_json())
    invalid["fallbacks"] = []
    invalid["ranked_workflow_ids"] = ["cg_none"]
    result = parse_formal_proposal(json.dumps(invalid))
    assert result.status == "malformed"
    assert result.proposal is None


def test_malformed_and_illegal_proposals_consume_only_proposal_slots() -> None:
    proposer = ScriptedFormalProposer(
        responses=[
            "not-json",
            _action_json(solver="direct"),
        ]
    )
    result = run_formal_regime_s(
        run_id="integrity",
        protocol_sha256="a" * 64,
        arm_id="structured",
        case_spec=list_smoke_suite()[0],
        contract=_s_contract(),
        proposer=proposer,
        epsilon_b=1e-30,
    )
    assert len(result.run.proposals) == 2
    assert len(result.run.executions) == 0
    assert [p.terminal_outcome for p in result.run.proposals] == ["malformed", "illegal"]
    assert result.run.terminal_outcome == "proposal_illegal"
    grammar_feedback = result.public_cards[1].public_history[0]["feedback"]
    assert grammar_feedback["failure_label"] == "proposal_grammar_failure"
    assert grammar_feedback["failure_stage"] == "proposal_parsing"
    assert grammar_feedback["revision_priority_1"] == "satisfy_exact_typed_tool_contract"
    assert grammar_feedback["revision_priority_2"] == "do_not_infer_or_execute_the_unparsed_action"
    assert "not-json" not in json.dumps(result.public_cards[1].public_history)
    grammar_state = compact_prompt_payload(result.public_cards[1])["atsolver_memory"][
        "branch_frontier"
    ]
    assert grammar_state["attempted_action_count"] == 0
    assert grammar_state["nonexecution_failure_counts"] == {
        "proposal_grammar_failure": 1
    }


def test_duplicate_proposal_is_charged_and_visible_without_second_execution() -> None:
    action = _action_json()
    result = run_formal_workload(
        run_id="duplicate-feedback-state",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=FormalWorkload(
            workload_id="private-duplicate-feedback-state",
            contract=_s_contract(proposal_budget=3, execution_budget=2),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(
            responses=[action, action, '{"kind":"stop"}']
        ),
        epsilon_b=1e-30,
        stop_on_first_accepted=False,
    )

    assert len(result.run.proposals) == 3
    assert len(result.run.executions) == 1
    assert result.run.proposals[1].terminal_outcome == "duplicate"
    duplicate_feedback = result.public_cards[2].public_history[1]["feedback"]
    assert duplicate_feedback["failure_label"] == "duplicate_action"
    assert duplicate_feedback["diagnosis_category"] == "proposal_duplication"
    state = compact_prompt_payload(result.public_cards[2])["atsolver_memory"][
        "branch_frontier"
    ]
    pair = next(iter(state["pair_evidence"].values()))
    assert pair["proposal_attempts"] == 2
    assert pair["trusted_execution_outcomes"] == 1
    assert pair["failure_label_counts"] == {"duplicate_action": 1}


def test_execution_budget_is_independent_of_proposal_budget() -> None:
    proposer = ScriptedFormalProposer(responses=[_action_json(), _action_json(solver="gmres")])
    result = run_formal_regime_s(
        run_id="separate-budgets",
        protocol_sha256="a" * 64,
        arm_id="structured",
        case_spec=list_smoke_suite()[0],
        contract=_s_contract(proposal_budget=2, execution_budget=1),
        proposer=proposer,
        epsilon_b=1e-30,
    )
    assert len(result.run.proposals) >= 1
    assert len(result.run.executions) <= 1


def test_workload_deadline_stops_further_provider_calls() -> None:
    class SlowProposer:
        calls = 0

        def propose(self, card):
            assert_identity_free(card.model_dump(mode="json"))
            self.calls += 1
            time.sleep(0.06)
            return parse_formal_proposal(_action_json())

    proposer = SlowProposer()
    contract = _s_contract(proposal_budget=3, execution_budget=3).model_copy(
        update={"workload_deadline_sec": 0.05}
    )
    result = run_formal_regime_s(
        run_id="hard-workload-deadline",
        protocol_sha256="a" * 64,
        arm_id="structured",
        case_spec=list_smoke_suite()[0],
        contract=contract,
        proposer=proposer,
        epsilon_b=1e-30,
    )
    assert proposer.calls == 1
    assert len(result.run.proposals) == 1
    assert len(result.run.executions) == 0
    assert result.run.terminal_outcome == "workload_deadline_exceeded"


def test_exact_formal_verifier_does_not_apply_ten_x_tolerance() -> None:
    A = np.eye(1)
    b = np.ones(1)
    x = np.array([1.0 + 5e-8])
    workflow = WorkflowSpec(
        workflow_id="exact-test",
        backend="scipy",
        solver="gmres",
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=10,
    )
    trace = ExecutionTrace(
        trace_id="exact",
        case_id="private-test-only",
        workflow_id="exact-test",
        status="completed",
        total_time_sec=0.0,
    )
    profile = profile_matrix(materialize_case(list_smoke_suite()[0]))
    validation = validate_formal_solution(
        A=A,
        b=b,
        x=x,
        workflow=workflow,
        trace=trace,
        profile=profile,
        contract=_s_contract(),
        epsilon_b=1e-30,
    )
    assert validation.accepted is False
    assert trace.true_relative_residual == pytest.approx(5e-8)


def test_formal_verifier_rejects_malformed_backend_solution_without_crashing() -> None:
    workflow = WorkflowSpec(
        workflow_id="malformed-backend-output",
        backend="scipy",
        solver="gmres",
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=10,
    )
    trace = ExecutionTrace(
        case_id="private-malformed-output",
        workflow_id=workflow.workflow_id,
        status="completed",
    )
    validation = validate_formal_solution(
        A=np.eye(2),
        b=np.ones(2),
        x=np.ones(3),
        workflow=workflow,
        trace=trace,
        profile=MatrixProfile(case_id="private-malformed-output"),
        contract=_s_contract(),
        epsilon_b=1e-30,
    )
    assert not validation.accepted
    assert "true_residual_computation_failed:ValueError" in validation.reasons


def test_formal_verifier_clears_stale_nan_for_non_finite_solution() -> None:
    workflow = WorkflowSpec(
        workflow_id="non-finite-solution",
        backend="scipy",
        solver="gmres",
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=10,
    )
    trace = ExecutionTrace(
        case_id="private-non-finite-solution",
        workflow_id=workflow.workflow_id,
        status="completed",
        true_relative_residual=float("nan"),
    )
    validation = validate_formal_solution(
        A=np.eye(2),
        b=np.ones(2),
        x=np.array([float("nan"), 0.0]),
        workflow=workflow,
        trace=trace,
        profile=MatrixProfile(case_id="private-non-finite-solution"),
        contract=_s_contract(),
        epsilon_b=1e-30,
    )
    assert not validation.accepted
    assert "non_finite_solution" in validation.reasons
    assert trace.true_relative_residual is None
    assert classify_failure(trace, validation).primary_failure == "non_finite_solution"


def test_formal_verifier_labels_non_finite_exact_residual() -> None:
    workflow = WorkflowSpec(
        workflow_id="non-finite-residual",
        backend="scipy",
        solver="gmres",
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=10,
    )
    trace = ExecutionTrace(
        case_id="private-non-finite-residual",
        workflow_id=workflow.workflow_id,
        status="completed",
    )
    with np.errstate(invalid="ignore"):
        validation = validate_formal_solution(
            A=np.array([[float("inf")]]),
            b=np.ones(1),
            x=np.zeros(1),
            workflow=workflow,
            trace=trace,
            profile=MatrixProfile(case_id="private-non-finite-residual"),
            contract=_s_contract(),
            epsilon_b=1e-30,
        )
    assert not validation.accepted
    assert "non_finite_true_residual" in validation.reasons
    assert trace.true_relative_residual is None
    assert classify_failure(trace, validation).primary_failure == "non_finite_true_residual"


def test_public_feedback_replaces_non_finite_numbers_with_null() -> None:
    feedback = project_public_feedback(
        {
            "accepted": False,
            "true_relative_residual": float("nan"),
            "residual_ratio_to_target": float("inf"),
        }
    )
    assert feedback["true_relative_residual"] is None
    assert feedback["residual_ratio_to_target"] is None


def test_non_finite_execution_is_charged_and_repair_loop_continues(monkeypatch) -> None:
    outcomes = [
        _TrustedActionOutcome(
            accepted=False,
            preprocess_time_sec=0.0,
            setup_time_sec=0.0,
            solve_time_sec=0.0,
            verify_time_sec=0.0,
            peak_rss_bytes=1_000_000,
            memory_estimate_bytes=1_000,
            matvec_count=2,
            preconditioner_apply_count=0,
            factor_nnz=None,
            fill_ratio=None,
            worst_true_relative_residual=float("nan"),
            failure_label="non_finite_solution",
            feedback={
                "accepted": False,
                "failure_label": "non_finite_solution",
                "true_relative_residual": float("nan"),
            },
            member_feedback=[
                {
                    "accepted": False,
                    "failure_label": "non_finite_solution",
                    "true_relative_residual": float("nan"),
                }
            ],
            lifecycle_events=[],
            member_residual_histories=[[1.0, float("nan")]],
        ),
        _TrustedActionOutcome(
            accepted=True,
            preprocess_time_sec=0.0,
            setup_time_sec=0.0,
            solve_time_sec=0.0,
            verify_time_sec=0.0,
            peak_rss_bytes=1_000_000,
            memory_estimate_bytes=1_000,
            matvec_count=3,
            preconditioner_apply_count=0,
            factor_nnz=None,
            fill_ratio=None,
            worst_true_relative_residual=1e-10,
            failure_label="none",
            feedback={
                "accepted": True,
                "failure_label": "none",
                "true_relative_residual": 1e-10,
            },
            member_feedback=[
                {
                    "accepted": True,
                    "failure_label": "none",
                    "true_relative_residual": 1e-10,
                }
            ],
            lifecycle_events=[],
            member_residual_histories=[[1.0, 1e-10]],
        ),
    ]

    def fake_execute(**_kwargs):
        return outcomes.pop(0)

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime._execute_trusted_action_isolated",
        fake_execute,
    )
    result = run_formal_workload(
        run_id="non-finite-repair-loop",
        protocol_sha256="a" * 64,
        arm_id="structured",
        workload=FormalWorkload(
            workload_id="private-non-finite-repair-loop",
            contract=_s_contract(proposal_budget=2, execution_budget=2),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json(solver="cg"),
                _action_json(solver="gmres"),
            ]
        ),
        epsilon_b=1e-30,
    )
    assert result.satisfied
    assert len(result.run.executions) == 2
    assert result.run.executions[0].failure_label == "non_finite_solution"
    assert result.run.executions[0].true_relative_residual is None
    assert result.run.executions[1].accepted
    assert result.terminal_feedback["accepted"] is True


@pytest.mark.parametrize("epsilon_b", [0.0, -1.0, float("nan")])
def test_formal_runtime_rejects_invalid_residual_denominator_floor(epsilon_b: float) -> None:
    workload = FormalWorkload(
        workload_id="invalid-epsilon-private",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    with pytest.raises(ValueError, match="epsilon_b must be finite and positive"):
        run_formal_workload(
            run_id="invalid-epsilon-run",
            protocol_sha256="a" * 64,
            arm_id="one_shot",
            workload=workload,
            proposer=ScriptedFormalProposer(responses=[_action_json()]),
            epsilon_b=epsilon_b,
        )


@pytest.mark.parametrize("solver", ["cg", "minres"])
def test_symmetric_solver_fails_closed_when_symmetry_evidence_is_unknown(solver: str) -> None:
    workflow = WorkflowSpec(
        workflow_id=f"unknown-symmetry-{solver}",
        backend="scipy",
        solver=solver,
        preconditioner="none",
        tolerance=1e-8,
        max_iterations=10,
        assumptions=["requires_symmetric"],
    )
    profile = MatrixProfile(
        case_id="private-unknown-symmetry",
        symmetry_error=None,
        spd_confidence="high" if solver == "cg" else "unknown",
    )
    trace = ExecutionTrace(
        case_id=profile.case_id,
        workflow_id=workflow.workflow_id,
        status="completed",
    )
    validation = validate_formal_solution(
        A=np.eye(1),
        b=np.ones(1),
        x=np.ones(1),
        workflow=workflow,
        trace=trace,
        profile=profile,
        contract=_s_contract(),
        epsilon_b=1e-30,
    )
    gate = validate_policy_workflow(workflow, profile=profile, metadata=ProblemMetadata())

    assert validation.accepted is False
    assert "requires_symmetric_evidence" in validation.reasons
    assert gate.accepted is False
    assert any("known_symmetric" in issue.code for issue in gate.errors)


def test_real_formal_regime_s_executes_one_typed_action() -> None:
    result = run_formal_regime_s(
        run_id="real-s",
        protocol_sha256="a" * 64,
        arm_id="one-shot",
        case_spec=list_smoke_suite()[0],
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
    )
    assert len(result.run.proposals) == 1
    assert len(result.run.executions) == 1
    assert result.satisfied is True
    assert result.run.terminal_outcome == "accepted"


def test_provider_cost_budget_blocks_execution_after_charging_proposal() -> None:
    class CostedProposer:
        def propose(self, _card):
            result = parse_formal_proposal(_action_json())
            return result.model_copy(
                update={
                    "provider_trace": {
                        "provider": "unit",
                        "model": "unit",
                        "endpoint": "unit",
                        "status": "success",
                        "latency_sec": 0.01,
                        "prompt_tokens": 10,
                        "completion_tokens": 10,
                        "provider_cost_usd": 0.02,
                    }
                }
            )

    contract = _s_contract().model_copy(update={"provider_cost_budget_usd": 0.01})
    result = run_formal_regime_s(
        run_id="provider-budget",
        protocol_sha256="a" * 64,
        arm_id="one_shot",
        case_spec=list_smoke_suite()[0],
        contract=contract,
        proposer=CostedProposer(),
        epsilon_b=1e-15,
    )
    assert len(result.run.proposals) == 1
    assert result.run.proposals[0].terminal_outcome == "unaffordable"
    assert result.run.physical_cost.provider_cost_usd == pytest.approx(0.02)
    assert result.run.executions == []
    assert result.run.terminal_outcome == "proposal_unaffordable"


def test_public_card_exposes_decremented_provider_cost_budget() -> None:
    class CapturingCostedProposer:
        def __init__(self) -> None:
            self.cards = []

        def propose(self, card):
            self.cards.append(card)
            result = parse_formal_proposal("not-json")
            return result.model_copy(
                update={
                    "provider_trace": {
                        "provider": "unit",
                        "model": "unit",
                        "endpoint": "unit",
                        "status": "success",
                        "latency_sec": 0.01,
                        "prompt_tokens": 10,
                        "completion_tokens": 10,
                        "provider_cost_usd": 0.01,
                    }
                }
            )

    proposer = CapturingCostedProposer()
    contract = _s_contract(proposal_budget=2, execution_budget=1).model_copy(
        update={"provider_cost_budget_usd": 0.03}
    )
    result = run_formal_regime_s(
        run_id="provider-budget-visible",
        protocol_sha256="a" * 64,
        arm_id="structured",
        case_spec=list_smoke_suite()[0],
        contract=contract,
        proposer=proposer,
        epsilon_b=1e-15,
    )

    assert len(result.run.proposals) == 2
    assert [card.remaining_provider_cost_budget_usd for card in proposer.cards] == pytest.approx(
        [0.03, 0.02]
    )


def test_formal_tuning_analysis_distinguishes_method_and_parameter_revisions() -> None:
    first = json.loads(_action_json(solver="gmres", preconditioner="none"))
    first["action"].update({"restart": 1, "maxiter": 1})
    second = json.loads(_action_json(solver="cg", preconditioner="jacobi"))
    third = json.loads(_action_json(solver="cg", preconditioner="jacobi"))
    third["action"]["maxiter"] = 700
    result = run_formal_workload(
        run_id="tuning-trace",
        protocol_sha256="a" * 64,
        arm_id="structured_free_parent",
        workload=FormalWorkload(
            workload_id="private-tuning",
            contract=_s_contract(proposal_budget=3, execution_budget=3),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(
            responses=[json.dumps(first), json.dumps(second), json.dumps(third)]
        ),
        epsilon_b=1e-30,
        stop_on_first_accepted=False,
    )
    campaign = FormalCampaignResult(
        campaign_id="tuning-campaign",
        protocol_sha256="a" * 64,
        arm_results={
            "structured_free_parent": [
                IsolatedFormalWorkloadResult(
                    result=result,
                    worker_audit=FormalWorkerAudit(
                        environment_fingerprint_sha256="b" * 64,
                        wall_time_sec=0.0,
                    ),
                )
            ]
        },
        summaries=[],
    )

    analysis = analyze_formal_tuning(campaign)
    summary = analysis.arm_summaries[0]

    assert summary.executed_action_count == 3
    assert summary.revision_count == 2
    assert summary.solver_change_count == 1
    assert summary.preconditioner_change_count == 1
    assert summary.parameter_only_revision_count == 1


def test_hard_action_timeout_is_charged_as_execution_failure() -> None:
    contract = _s_contract(proposal_budget=1, execution_budget=1).model_copy(
        update={"per_action_timeout_sec": 1e-9}
    )
    result = run_formal_workload(
        run_id="hard-timeout",
        protocol_sha256="a" * 64,
        arm_id="timeout-test",
        workload=FormalWorkload(
            workload_id="private-timeout",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
    )
    assert len(result.run.proposals) == 1
    assert len(result.run.executions) == 1
    assert result.run.executions[0].failure_label == "timeout"
    assert result.run.terminal_outcome == "execution_failed"


def test_native_action_abort_isolated_with_auditable_unknown_breakdown() -> None:
    workload = FormalWorkload(
        workload_id="private-native-abort",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    parsed = parse_formal_proposal(_action_json())
    assert parsed.proposal is not None
    outcome = _execute_trusted_action_isolated(
        workload=workload,
        proposal=parsed.proposal,
        workflow=WorkflowSpec(
            workflow_id="native-abort-test",
            backend="scipy",
            solver="cg",
            preconditioner="none",
        ),
        epsilon_b=1e-30,
        validate_setup_fingerprint=True,
        timeout_sec=5.0,
        _worker_target=_native_abort_action_worker,
    )
    assert outcome.accepted is False
    assert outcome.failure_label == "native_action_crash"
    assert outcome.action_worker_exitcode == -signal.SIGABRT
    assert outcome.action_worker_wall_time_sec is not None
    assert outcome.setup_time_sec is None
    assert outcome.solve_time_sec is None


def test_a_worker_that_dies_before_readiness_is_not_a_numerical_crash() -> None:
    """A session that never launched says nothing about the configuration.

    The failure label drives the diagnosis the policy is given. Labelling a
    launch failure as a crash sends the policy to the solver and preconditioner
    axes to revise a choice that was never exercised, which is how an
    infrastructure problem turns into an apparent numerical one.
    """

    workload = FormalWorkload(
        workload_id="w-prelaunch",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    parsed = parse_formal_proposal(_action_json())
    assert parsed.proposal is not None
    outcome = _execute_trusted_action_isolated(
        workload=workload,
        proposal=parsed.proposal,
        workflow=WorkflowSpec(
            workflow_id="native-prelaunch-test",
            backend="scipy",
            solver="cg",
            preconditioner="none",
        ),
        epsilon_b=1e-30,
        validate_setup_fingerprint=True,
        timeout_sec=5.0,
        _worker_target=_native_prelaunch_abort_worker,
    )

    assert outcome.accepted is False
    assert outcome.failure_label == "action_worker_session_launch_failure"

    diagnosis = diagnose_public_feedback(
        {"accepted": False, "failure_label": outcome.failure_label},
        contract=workload.contract,
    )
    assert diagnosis["diagnosis_category"] == "native_infrastructure_binding_failure"
    assert diagnosis["revision_priority_1"] == "switch_backend"


def test_retiming_does_not_treat_crashed_action_as_zero_cost() -> None:
    crashed = ExecutionCharge(
        execution_index=0,
        action_sha256="a" * 64,
        source_proposal_index=0,
        preprocess_time_sec=None,
        setup_time_sec=None,
        solve_time_sec=None,
        verify_time_sec=None,
        action_worker_wall_time_sec=0.25,
        accepted=False,
        failure_label="native_action_crash",
    )
    assert _execution_component_cost_or_none(crashed) is None


def test_already_expired_workload_deadline_blocks_provider_and_execution() -> None:
    contract = _s_contract(proposal_budget=1, execution_budget=1).model_copy(
        update={"workload_deadline_sec": 1e-12}
    )
    result = run_formal_workload(
        run_id="deadline-contract",
        protocol_sha256="a" * 64,
        arm_id="deadline-test",
        workload=FormalWorkload(
            workload_id="private-deadline",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
    )
    assert result.run.proposals == []
    assert result.run.executions == []
    assert result.run.terminal_outcome == "workload_deadline_exceeded"


def test_assigned_q_lifecycle_mismatch_is_rejected_before_execution() -> None:
    contract = WorkloadContract(
        contract_id="formal-q-lifecycle",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
        allow_direct=False,
    )
    result = run_formal_workload(
        run_id="q-lifecycle-mismatch",
        protocol_sha256="a" * 64,
        arm_id="warm_start",
        workload=FormalWorkload(
            workload_id="private-q-lifecycle",
            contract=contract,
            case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
        required_lifecycle=FormalLifecycleIntent(
            initial_guess="previous_verified_solution", setup_operation="rebuild"
        ),
    )
    assert result.run.proposals[0].parse_status == "valid"
    assert result.run.proposals[0].legality_status == "illegal"
    assert result.run.proposals[0].legality_reason == "assigned_lifecycle_intervention_mismatch"
    assert result.public_cards[0].required_lifecycle_intervention == FormalLifecycleIntent(
        initial_guess="previous_verified_solution", setup_operation="rebuild"
    )
    compact = compact_prompt_payload(result.public_cards[0])
    assert compact["required_lifecycle_intervention"] == {
        "initial_guess": "previous_verified_solution",
        "setup_operation": "rebuild",
    }
    assert compact["atsolver_memory"]["lifecycle_state"] == {
        "previous_verified_solution_available": False,
        "cross_matrix_setup_reuse_supported": False,
        "remaining_systems_including_current": 2,
    }
    assert result.run.executions == []
    assert result.run.terminal_outcome == "proposal_illegal"


def test_q_public_memory_scopes_search_to_current_position() -> None:
    contract = WorkloadContract(
        contract_id="formal-q-position-scoped-memory",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=3,
        trusted_execution_budget=3,
        allow_direct=False,
    )
    prior_policy = {
        "sequence_position": 0,
        "action_sha256": "b" * 64,
        "action": {
            "execution_platform": "python_reference_v1",
            "backend": "scipy",
            "solver": "cg",
            "preconditioner": "none",
            "local_parameters": {},
        },
        "lifecycle": {
            "initial_guess": "zero",
            "setup_operation": "rebuild",
            "rhs_per_setup": 1,
            "native_rhs_block_size": 1,
        },
    }
    history = [
        {
            **prior_policy,
            "feedback": {
                "accepted": True,
                "preprocess_time_sec": 0.1,
                "setup_time_sec": 0.2,
                "solve_time_sec": 0.3,
                "verify_time_sec": 0.4,
            },
        },
        {
            "sequence_position": 1,
            "action_sha256": "c" * 64,
            "action": {
                "execution_platform": "python_reference_v1",
                "backend": "scipy",
                "solver": "gmres",
                "preconditioner": "none",
                "local_parameters": {},
            },
            "lifecycle": {
                "initial_guess": "zero",
                "setup_operation": "rebuild",
                "rhs_per_setup": 1,
                "native_rhs_block_size": 1,
            },
            "feedback": {
                "accepted": False,
                "failure_label": "true_residual_rejection",
                "failure_stage": "verification",
            },
        },
    ]
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=1,
        remaining_executions=2,
        public_history=history,
        sequence_position=1,
        prior_committed_policy=prior_policy,
    )

    assert [row["sequence_position"] for row in card.public_history] == [1]
    assert card.verified_incumbent_deployment_time_sec is None
    assert card.memory_state.incumbent.verified is False
    assert card.memory_state.prior_committed_policy == prior_policy
    assert card.memory_state.branch_frontier["tried_legal_pairs"] == ["gmres|none"]
    compact = compact_prompt_payload(card)
    assert compact["atsolver_memory"]["prior_committed_policy"][
        "sequence_position"
    ] == 0
    assert len(compact["atsolver_memory"]["current_unit_history"]) == 1


def test_incomplete_q_sequence_reports_global_coverage_shortfall() -> None:
    contract = WorkloadContract(
        contract_id="formal-q-incomplete",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
    )
    result = run_formal_workload(
        run_id="q-incomplete-coverage",
        protocol_sha256="a" * 64,
        arm_id="policy_carryover",
        workload=FormalWorkload(
            workload_id="private-q-incomplete",
            contract=contract,
            case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(
            responses=[_action_json(), '{"kind":"action","unexpected":true}']
        ),
        epsilon_b=1e-30,
    )

    assert result.satisfied is False
    assert result.run.terminal_outcome == "proposal_invalid"
    assert len(result.run.executions) == 1
    assert result.terminal_feedback["accepted"] is False
    assert result.terminal_feedback["failure_label"] == "coverage_shortfall"
    assert result.terminal_feedback["diagnosis_category"] == "sequence_coverage_shortfall"
    assert result.terminal_feedback["achieved_coverage"] == pytest.approx(0.5)
    assert result.terminal_feedback["completed_system_count"] == 1
    assert result.terminal_feedback["required_system_count"] == 2
    assert result.terminal_feedback["missing_member_count"] == 1


def test_formal_gate_enforces_the_same_ilu_bounds_exposed_to_the_provider() -> None:
    payload = json.loads(_action_json(solver="gmres", preconditioner="ilu"))
    payload["action"]["preconditioner_options"] = {"drop_tol": 1e-4, "fill_factor": 51.0}
    result = run_formal_workload(
        run_id="formal-ilu-bound",
        protocol_sha256="a" * 64,
        arm_id="bound-test",
        workload=FormalWorkload(
            workload_id="private-ilu-bound",
            contract=_s_contract(proposal_budget=1, execution_budget=1),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[json.dumps(payload)]),
        epsilon_b=1e-30,
    )
    assert result.run.proposals[0].parse_status == "malformed"
    assert result.run.proposals[0].legality_status == "not_checked"
    assert result.run.executions == []


def test_unified_formal_m_reuses_one_setup_across_rhs() -> None:
    contract = WorkloadContract(
        contract_id="formal-m",
        regime="M",
        system_count=1,
        rhs_count=3,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
    )
    result = run_formal_workload(
        run_id="formal-m-shared",
        protocol_sha256="a" * 64,
        arm_id="validated_setup_reuse",
        workload=FormalWorkload(
            workload_id="private-m",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0, 1, 2],
        ),
        proposer=ScriptedFormalProposer(
            responses=[_action_json_with_lifecycle(setup_operation="reuse_same_matrix")]
        ),
        epsilon_b=1e-30,
    )
    assert result.regime == "M"
    assert result.satisfied is True
    assert len(result.run.executions) == 1
    assert len(result.member_feedback) == 3
    assert sum(float(row["setup_time_sec"] or 0.0) > 0.0 for row in result.member_feedback) <= 1
    assert [event.setup_operation for event in result.lifecycle_events] == [
        "build",
        "reuse_same_matrix",
        "reuse_same_matrix",
    ]
    assert len({event.matrix_fingerprint_sha256 for event in result.lifecycle_events}) == 1
    assert all(event.setup_validity_checked for event in result.lifecycle_events)


@pytest.mark.parametrize("failed_call", [1, 2])
def test_multi_rhs_rejection_reports_rejected_member_cause_regardless_of_order(
    monkeypatch, failed_call: int
) -> None:
    from agentic_solver.backends.registry import DEFAULT_BACKEND_REGISTRY

    contract = WorkloadContract(
        contract_id=f"formal-m-partial-failure-{failed_call}",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
        allow_direct=False,
    )
    workload = FormalWorkload(
        workload_id=f"private-m-partial-failure-{failed_call}",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )
    proposal_result = parse_formal_proposal(
        _action_json_with_lifecycle(setup_operation="rebuild")
    )
    assert proposal_result.proposal is not None
    real_backend = DEFAULT_BACKEND_REGISTRY.get("scipy")

    class OneMemberFailureBackend:
        def __init__(self) -> None:
            self.calls = 0

        def solve(self, case, action):
            self.calls += 1
            result = real_backend.solve(case, action)
            if self.calls == failed_call:
                return replace(
                    result,
                    x=None,
                    trace=result.trace.model_copy(
                        update={
                            "status": "exception",
                            "convergence_reason": "solver_exception",
                            "exception_type": "SyntheticMemberFailure",
                        }
                    ),
                )
            return result

    monkeypatch.setattr(
        DEFAULT_BACKEND_REGISTRY,
        "get",
        lambda _backend_id: OneMemberFailureBackend(),
    )
    cases = _materialize_workload_cases(workload)
    outcome = _execute_trusted_action(
        workload=workload,
        cases=cases,
        profiles=[profile_matrix(case) for case in cases],
        proposal=proposal_result.proposal,
        workflow=WorkflowSpec(
            workflow_id="m-partial-failure",
            backend="scipy",
            solver="cg",
            preconditioner="jacobi",
            tolerance=contract.target_tolerance,
            max_iterations=1000,
            assumptions=["requires_spd", "requires_symmetric"],
        ),
        epsilon_b=1e-30,
        validate_setup_fingerprint=True,
    )

    assert outcome.accepted is False
    assert outcome.failure_label == "solver_exception"
    assert outcome.feedback["accepted"] is False
    assert outcome.feedback["failure_label"] == "solver_exception"
    labels = [row["failure_label"] for row in outcome.member_feedback]
    assert labels.count("none") == 1
    assert labels.count("solver_exception") == 1
    assert outcome.feedback["member_count"] == 2
    assert outcome.feedback["accepted_member_count"] == 1
    assert outcome.feedback["rejected_member_count"] == 1
    assert outcome.feedback["failure_label_counts"] == {"solver_exception": 1}


def test_multi_member_primary_failure_is_order_invariant() -> None:
    left = _aggregate_action_failure_label(
        accepted=False,
        acceptance_flags=[False, False, False],
        failure_labels=["timeout", "solver_exception", "timeout"],
    )
    right = _aggregate_action_failure_label(
        accepted=False,
        acceptance_flags=[False, False, False],
        failure_labels=["solver_exception", "timeout", "timeout"],
    )
    assert left == right == "timeout"


def test_m_workload_session_reuses_compatible_setup_across_proposals() -> None:
    contract = WorkloadContract(
        contract_id="formal-m-cross-proposal",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
        memory_contract_scope="workload_retained_rss",
    )
    workload = FormalWorkload(
        workload_id="private-m-cross-proposal",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )
    result = run_formal_workload(
        run_id="formal-m-cross-proposal",
        protocol_sha256="a" * 64,
        arm_id="joint_structured",
        workload=workload,
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(
                    solver="cg",
                    preconditioner="jacobi",
                    setup_operation="build",
                ),
                _action_json_with_lifecycle(
                    solver="gmres",
                    preconditioner="jacobi",
                    setup_operation="reuse_same_matrix",
                ),
            ]
        ),
        epsilon_b=1e-30,
        stop_on_first_accepted=False,
    )

    assert result.satisfied
    assert len(result.run.executions) == 2
    assert result.run.executions[1].setup_time_sec == pytest.approx(0.0)
    assert result.run.executions[1].retained_rss_bytes is not None
    assert result.lifecycle_events[0].setup_operation == "build"
    assert result.lifecycle_events[2].setup_operation == "reuse_same_matrix"


def test_m_workload_session_recovers_with_clean_build_after_timeout(monkeypatch) -> None:
    class FakeTrustedActionSession:
        instances = []

        def __init__(self, *, workload, epsilon_b, validate_setup_fingerprint) -> None:
            self.workload = workload
            self.epsilon_b = epsilon_b
            self.validate_setup_fingerprint = validate_setup_fingerprint
            self.available = True
            self.closed = False
            self.instances.append(self)

        def execute(self, *, proposal, workflow, timeout_sec):
            if not self.available:
                return unified_runtime._action_worker_failure_outcome(
                    label="workload_session_unavailable",
                    elapsed=0.0,
                    exitcode=None,
                )
            if len(self.instances) == 1:
                self.available = False
                return unified_runtime._action_worker_failure_outcome(
                    label="timeout",
                    elapsed=float(timeout_sec or 0.0),
                    exitcode=None,
                    timed_out=True,
                )
            cases = unified_runtime._materialize_workload_cases(self.workload)
            return unified_runtime._execute_trusted_action(
                workload=self.workload,
                cases=cases,
                profiles=[profile_matrix(case) for case in cases],
                proposal=proposal,
                workflow=workflow,
                epsilon_b=self.epsilon_b,
                validate_setup_fingerprint=self.validate_setup_fingerprint,
                retained_setup_cache={},
            )

        def close(self, *, force=False) -> None:
            self.available = False
            self.closed = True

    monkeypatch.setattr(unified_runtime, "_TrustedActionSession", FakeTrustedActionSession)
    contract = WorkloadContract(
        contract_id="formal-m-timeout-recovery",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
        memory_contract_scope="workload_retained_rss",
    )
    result = run_formal_workload(
        run_id="formal-m-timeout-recovery",
        protocol_sha256="a" * 64,
        arm_id="joint_structured",
        workload=FormalWorkload(
            workload_id="private-m-timeout-recovery",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0, 1],
        ),
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(
                    solver="gmres",
                    preconditioner="jacobi",
                    setup_operation="build",
                ),
                _action_json_with_lifecycle(
                    solver="cg",
                    preconditioner="jacobi",
                    setup_operation="build",
                ),
            ]
        ),
        epsilon_b=1e-30,
    )

    assert result.satisfied
    assert [execution.failure_label for execution in result.run.executions] == [
        "timeout",
        "none",
    ]
    assert [execution.accepted for execution in result.run.executions] == [False, True]
    assert len(FakeTrustedActionSession.instances) == 2
    assert FakeTrustedActionSession.instances[0].closed
    assert result.public_cards[1].lifecycle_state == {
        "retained_setup_session_available": False,
        "clean_session_rebuild_required": True,
        "cross_matrix_setup_reuse_supported": False,
    }


def test_m_workload_session_does_not_fake_reuse_after_timeout(monkeypatch) -> None:
    class FakeTrustedActionSession:
        instances = []

        def __init__(self, **_kwargs) -> None:
            self.available = True
            self.closed = False
            self.instances.append(self)

        def execute(self, *, proposal, workflow, timeout_sec):
            del proposal, workflow
            if not self.available:
                return unified_runtime._action_worker_failure_outcome(
                    label="workload_session_unavailable",
                    elapsed=0.0,
                    exitcode=None,
                )
            self.available = False
            return unified_runtime._action_worker_failure_outcome(
                label="timeout",
                elapsed=float(timeout_sec or 0.0),
                exitcode=None,
                timed_out=True,
            )

        def close(self, *, force=False) -> None:
            self.available = False
            self.closed = True

    monkeypatch.setattr(unified_runtime, "_TrustedActionSession", FakeTrustedActionSession)
    contract = WorkloadContract(
        contract_id="formal-m-timeout-reuse",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
        memory_contract_scope="workload_retained_rss",
    )
    result = run_formal_workload(
        run_id="formal-m-timeout-reuse",
        protocol_sha256="a" * 64,
        arm_id="joint_structured",
        workload=FormalWorkload(
            workload_id="private-m-timeout-reuse",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0, 1],
        ),
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(
                    solver="gmres",
                    preconditioner="jacobi",
                    setup_operation="build",
                ),
                _action_json_with_lifecycle(
                    solver="cg",
                    preconditioner="jacobi",
                    setup_operation="reuse_same_matrix",
                ),
            ]
        ),
        epsilon_b=1e-30,
    )

    assert not result.satisfied
    assert [execution.failure_label for execution in result.run.executions] == [
        "timeout",
        "workload_session_unavailable",
    ]
    assert len(FakeTrustedActionSession.instances) == 1
    assert result.public_cards[1].lifecycle_state["clean_session_rebuild_required"] is True


def test_unified_formal_q_uses_verified_warm_start_without_cross_matrix_setup_reuse() -> None:
    contract = WorkloadContract(
        contract_id="formal-q",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
    )
    workload = FormalWorkload(
        workload_id="private-q",
        contract=contract,
        case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    warm = run_formal_workload(
        run_id="formal-q-warm",
        protocol_sha256="a" * 64,
        arm_id="warm_start",
        workload=workload,
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(
                    initial_guess="previous_verified_solution",
                    setup_operation="rebuild",
                ),
                _action_json_with_lifecycle(
                    initial_guess="previous_verified_solution",
                    setup_operation="rebuild",
                ),
            ]
        ),
        epsilon_b=1e-30,
    )
    assert warm.satisfied is True
    assert len(warm.member_feedback) == 2
    assert warm.lifecycle_events[0].initial_guess_used is False
    assert warm.lifecycle_events[1].initial_guess_used is True
    assert warm.lifecycle_events[1].source_previous_member_verified is True
    assert all(bool(row["accepted"]) for row in warm.member_feedback)
    assert all(row["true_relative_residual"] is not None for row in warm.member_feedback)
    assert warm.run.executions[0].verify_time_sec > 0.0

    illegal_reuse = run_formal_workload(
        run_id="formal-q-illegal-reuse",
        protocol_sha256="a" * 64,
        arm_id="cross-matrix-reuse-disallowed",
        workload=workload.model_copy(
            update={
                "contract": workload.contract.model_copy(
                    update={"proposal_budget": 1, "trusted_execution_budget": 1}
                )
            }
        ),
        proposer=ScriptedFormalProposer(
            responses=[_action_json_with_lifecycle(setup_operation="reuse_same_matrix")]
        ),
        epsilon_b=1e-30,
    )
    assert illegal_reuse.run.terminal_outcome == "proposal_illegal"
    assert illegal_reuse.run.executions == []


def test_q_multi_rhs_warm_start_audit_tracks_same_rhs_verified_source(monkeypatch) -> None:
    """A failed neighboring RHS must not corrupt same-RHS warm-start provenance."""
    from agentic_solver.backends.registry import DEFAULT_BACKEND_REGISTRY

    contract = WorkloadContract(
        contract_id="formal-q-multi-rhs-audit",
        regime="Q",
        system_count=2,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=0.75,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
        allow_direct=False,
    )
    workload = FormalWorkload(
        workload_id="private-q-multi-rhs-audit",
        contract=contract,
        case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )
    proposal_result = parse_formal_proposal(
        _action_json_with_lifecycle(
            initial_guess="previous_verified_solution",
            setup_operation="rebuild",
        )
    )
    assert proposal_result.proposal is not None
    proposal = proposal_result.proposal
    workflow = WorkflowSpec(
        workflow_id="q-multi-rhs-audit",
        backend="scipy",
        solver="cg",
        preconditioner="jacobi",
        tolerance=contract.target_tolerance,
        max_iterations=1000,
        assumptions=["requires_spd", "requires_symmetric"],
    )
    real_backend = DEFAULT_BACKEND_REGISTRY.get("scipy")

    class OneNeighborFailureBackend:
        def __init__(self) -> None:
            self.zero_start_calls = 0

        def solve(self, case, action):
            self.zero_start_calls += 1
            result = real_backend.solve(case, action)
            if self.zero_start_calls == 2:
                return replace(
                    result,
                    x=None,
                    trace=result.trace.model_copy(
                        update={
                            "status": "exception",
                            "convergence_reason": "solver_exception",
                            "exception_type": "SyntheticNeighborFailure",
                        }
                    ),
                )
            return result

        def solve_with_initial_guess(self, case, action, initial_guess):
            return real_backend.solve_with_initial_guess(case, action, initial_guess)

    monkeypatch.setattr(DEFAULT_BACKEND_REGISTRY, "get", lambda _backend_id: OneNeighborFailureBackend())
    cases = _materialize_workload_cases(workload)
    outcome = _execute_trusted_action(
        workload=workload,
        cases=cases,
        profiles=[profile_matrix(case) for case in cases],
        proposal=proposal,
        workflow=workflow,
        epsilon_b=1e-30,
        validate_setup_fingerprint=True,
    )
    assert len(outcome.lifecycle_events) == 4
    assert outcome.lifecycle_events[1].accepted is False
    assert outcome.lifecycle_events[2].initial_guess_used is True
    assert outcome.lifecycle_events[2].source_previous_member_verified is True


def test_workload_scoped_worker_records_environment_and_rss_isolation() -> None:
    contract = _s_contract(proposal_budget=1, execution_budget=1)
    isolated = run_formal_workload_isolated(
        run_id="isolated-s",
        protocol_sha256="a" * 64,
        arm_id="one-shot",
        workload=FormalWorkload(
            workload_id="private-isolated-s",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert isolated.worker_error is None
    assert isolated.result is not None and isolated.result.satisfied is True
    assert isolated.worker_audit.process_start_method == "spawn"
    assert isolated.worker_audit.environment_fingerprint_sha256 == environment_fingerprint()
    assert isolated.worker_audit.worker_pid is not None


def test_isolated_worker_drains_large_result_before_joining() -> None:
    proposal_count = 96
    isolated = run_formal_workload_isolated(
        run_id="isolated-large-result",
        protocol_sha256="a" * 64,
        arm_id="malformed-search",
        workload=FormalWorkload(
            workload_id="private-isolated-large-result",
            contract=_s_contract(
                proposal_budget=proposal_count,
                execution_budget=1,
            ),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=["not-json"] * proposal_count),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )

    assert isolated.worker_error is None
    assert isolated.result is not None
    assert len(isolated.result.run.proposals) == proposal_count
    assert len(isolated.result.public_cards) == proposal_count


def test_frozen_corpus_uses_controller_selected_accepted_execution() -> None:
    first = ExecutionCharge(
        execution_index=0,
        action_sha256="1" * 64,
        source_proposal_index=0,
        solve_time_sec=1.0,
        accepted=True,
    )
    selected = ExecutionCharge(
        execution_index=1,
        action_sha256="2" * 64,
        source_proposal_index=1,
        solve_time_sec=0.1,
        accepted=True,
    )

    class Result:
        accepted_action_sha256 = "2" * 64

        class Run:
            executions = [first, selected]

        run = Run()

    assert _selected_accepted_execution(Result()) == selected


def test_workload_scoped_worker_peak_memory_is_authoritative_for_acceptance() -> None:
    contract = _s_contract(proposal_budget=1, execution_budget=1).model_copy(
        update={"peak_memory_bytes": 1}
    )
    isolated = run_formal_workload_isolated(
        run_id="isolated-memory-contract",
        protocol_sha256="a" * 64,
        arm_id="one-shot",
        workload=FormalWorkload(
            workload_id="private-isolated-memory-contract",
            contract=contract,
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
        ),
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )

    assert isolated.result is not None
    assert isolated.result.satisfied is False
    action_peak = max(
        (row.peak_rss_bytes or 0 for row in isolated.result.run.executions),
        default=0,
    )
    assert isolated.result.run.physical_cost.peak_rss_bytes == max(
        isolated.worker_audit.peak_rss_bytes or 0,
        action_peak,
    )
    assert isolated.result.run.physical_cost.time_to_first_verified_solution_sec is None
    assert isolated.result.terminal_feedback["failure_label"] == "worker_peak_rss_contract_exceeded"
    assert isolated.result.accepted_action_sha256 is None
    assert isolated.result.accepted_action_sha256s == []
    assert isolated.result.cost_summary.selected_incumbent_numerical_cost_sec is None
    assert all(not row.accepted for row in isolated.result.run.executions)
    assert all(not bool(row["accepted"]) for row in isolated.result.member_feedback)
    assert all(not event.accepted for event in isolated.result.lifecycle_events)
    assert all(not event.committed_to_sequence for event in isolated.result.lifecycle_events)


def test_formal_action_identity_ignores_non_authoritative_tolerance_hint() -> None:
    first = parse_formal_proposal(_action_json()).proposal
    payload = json.loads(_action_json())
    payload["action"]["tolerance_hint"] = 0.5
    second = parse_formal_proposal(json.dumps(payload)).proposal
    assert first is not None and second is not None
    assert formal_proposal_sha256(first) == formal_proposal_sha256(second)


def test_rq1_campaign_runs_llm_arms_and_explicit_controls(tmp_path) -> None:
    workload = FormalWorkload(
        workload_id="private-rq1",
        contract=_s_contract(proposal_budget=2, execution_budget=2),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    def factory(_arm_id: str):
        return ScriptedFormalProposer(responses=[_action_json(), _action_json(solver="gmres")])

    campaign = run_rq1_matched_campaign(
        campaign_id="rq1-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        proposer_factory=factory,
        horizon=2,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
        random_seed=7,
    )
    assert set(campaign.arm_results) == {
        "package_default",
        "expert_rules",
        "random_legal_search",
        "one_shot",
        "independent_best_of_n",
        "state_only_sequential",
        "structured_free_parent",
        "fixed_gmres_no_pc",
    }
    assert len(campaign.summaries) == 8
    assert all(summary.run_count == 1 for summary in campaign.summaries)
    summaries = {summary.arm_id: summary for summary in campaign.summaries}
    assert summaries["one_shot"].declared_proposal_budget == 1
    assert summaries["one_shot"].comparison_budget_class == "one_step_reference"
    assert summaries["structured_free_parent"].declared_proposal_budget == 2
    assert summaries["structured_free_parent"].comparison_budget_class == "horizon_matched_search"
    sequential_result = campaign.arm_results["structured_free_parent"][0].result
    assert sequential_result is not None
    assert sequential_result.private_proposals[0].proposal.action is not None
    assert sequential_result.private_proposals[0].proposal.action.solver == "cg"
    assert sequential_result.private_proposals[0].proposal_origin == "scripted"
    fixed_result = campaign.arm_results["fixed_gmres_no_pc"][0].result
    assert fixed_result is not None
    assert fixed_result.private_proposals[0].proposal.action is not None
    assert fixed_result.private_proposals[0].proposal.action.solver == "gmres"
    assert fixed_result.private_proposals[0].proposal_origin == "deterministic_control"
    assert sequential_result.run.physical_cost.time_to_first_verified_solution_sec is not None
    assert (
        sequential_result.run.physical_cost.time_to_first_verified_solution_sec
        <= sequential_result.run.physical_cost.workload_wall_time_sec
    )
    independent_result = campaign.arm_results["independent_best_of_n"][0].result
    state_only_result = campaign.arm_results["state_only_sequential"][0].result
    assert independent_result is not None and state_only_result is not None
    assert [card.remaining_proposal_slots for card in independent_result.public_cards] == [2, 2]
    assert [card.remaining_execution_slots for card in independent_result.public_cards] == [2, 2]
    assert [card.remaining_proposal_slots for card in state_only_result.public_cards] == [2, 1]
    assert [card.remaining_execution_slots for card in state_only_result.public_cards] == [2, 1]
    artifacts = write_formal_campaign(campaign, tmp_path / "rq1")
    assert set(artifacts) == {
        "private_campaign_json",
        "private_lifecycle_jsonl",
        "private_completion_json",
        "public_campaign_json",
        "public_arm_summary_csv",
        "public_integrity_json",
    }
    public_payload = json.loads((tmp_path / "rq1" / "public" / "campaign_summary.json").read_text())
    public_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((tmp_path / "rq1" / "public").iterdir())
        if path.is_file()
    )
    for private_value in ("private-rq1", "rq1-unit", "/Users/private/research", "worker_error"):
        assert private_value not in public_text
    for forbidden_key in ("workload_id", "case_id", "matrix_sha256", "rhs_sha256"):
        assert forbidden_key not in public_text
    assert public_payload["campaign_id"].startswith("campaign_")
    resumed_campaign, resumed_artifacts = load_completed_campaign(
        tmp_path / "rq1", expected_campaign_id="rq1-unit", expected_protocol_sha256="a" * 64
    )
    assert resumed_campaign.campaign_id == "rq1-unit"
    assert set(resumed_artifacts) == set(artifacts)

    compatibility_dir = tmp_path / "rq1-schema-compat"
    write_formal_campaign(campaign, compatibility_dir)
    compatibility_campaign_path = compatibility_dir / "private" / "campaign.json"
    compatibility_payload = json.loads(compatibility_campaign_path.read_text())
    for arm_rows in compatibility_payload["arm_results"].values():
        for row in arm_rows:
            if row.get("result") is not None:
                row["result"].pop("cost_summary", None)
    compatibility_campaign_path.write_text(
        json.dumps(compatibility_payload, indent=2), encoding="utf-8"
    )
    compatibility_marker_path = compatibility_dir / "private" / "campaign_completion.json"
    compatibility_marker = json.loads(compatibility_marker_path.read_text())
    compatibility_marker["campaign_sha256"] = canonical_sha256(compatibility_payload)
    compatibility_marker["artifact_sha256s"]["private_campaign_json"] = hashlib.sha256(
        compatibility_campaign_path.read_bytes()
    ).hexdigest()
    compatibility_marker_path.write_text(
        json.dumps(compatibility_marker, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    compatible_campaign, _ = load_completed_campaign(
        compatibility_dir,
        expected_campaign_id="rq1-unit",
        expected_protocol_sha256="a" * 64,
    )
    assert compatible_campaign.arm_results["one_shot"][0].result is not None
    assert (
        compatible_campaign.arm_results["one_shot"][0].result.cost_summary
        is not None
    )

    bundle = build_reproducibility_bundle(
        repo_root=tmp_path,
        result_root=tmp_path / "rq1",
        output_dir=tmp_path / "rq1" / "reproducibility",
    )
    assert bundle["status"] == "complete"
    indexed = {row["path"] for row in bundle["artifacts"]}
    assert "reproducibility/replay_certificates.json" in indexed

    leaky_private_campaign = campaign.model_copy(
        update={
            "campaign_id": "private-leaky-campaign",
            "integrity_violations": [
                "private-rq1:/Users/private/research:matrix_sha256=secret"
            ],
        }
    )
    write_formal_campaign(leaky_private_campaign, tmp_path / "leaky")
    leaky_public_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((tmp_path / "leaky" / "public").iterdir())
        if path.is_file()
    )
    assert "/Users/private/research" not in leaky_public_text
    assert "matrix_sha256=secret" not in leaky_public_text
    assert '"integrity_violation_count": 1' in leaky_public_text


def test_seeded_atsolver_summary_reports_its_actual_search_budget_class() -> None:
    workload = FormalWorkload(
        workload_id="seeded-budget-class",
        contract=_s_contract(proposal_budget=3, execution_budget=3),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    campaign = run_rq1_matched_campaign(
        campaign_id="seeded-budget-class",
        protocol_sha256="a" * 64,
        workload=workload,
        proposer_factory=lambda _arm_id: ScriptedFormalProposer(
            responses=[
                _action_json(solver="cg"),
                _action_json(solver="gmres"),
                _action_json(solver="cg", preconditioner="jacobi"),
            ]
        ),
        horizon=3,
        best_of_n_width=2,
        seeded_repair_protocol=SeededRepairProtocol(
            initial_width=2,
            frontier_width=1,
            repairs_per_branch=1,
        ),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
        random_seed=7,
        active_arms=["best_of_n_seeded_atsolver"],
    )

    summary = campaign.summaries[0]
    assert summary.declared_proposal_budget == 3
    assert summary.declared_trusted_execution_budget == 3
    assert summary.comparison_budget_class == "seeded_sequential_search"


def test_aggregate_marks_missing_worker_result_as_incomplete_accounting() -> None:
    workload = FormalWorkload(
        workload_id="private-worker-failure",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    campaign = run_rq1_matched_campaign(
        campaign_id="worker-failure-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        proposer_factory=lambda _arm_id: ScriptedFormalProposer(responses=[_action_json()]),
        horizon=1,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
        random_seed=7,
    )
    original = campaign.arm_results["one_shot"][0]
    failed = original.model_copy(update={"result": None, "worker_error": "worker_timeout"})
    failed_campaign = campaign.model_copy(update={"arm_results": {"one_shot": [failed]}})

    rows = _campaign_rows(
        failed_campaign,
        block_by_provenance={},
        matrix_by_provenance={},
    )

    assert len(rows) == 1
    assert rows[0]["run_record_available"] is False
    assert rows[0]["workload_id"] == "private-worker-failure"
    assert rows[0]["infrastructure_failure"] is True
    assert rows[0]["physical_accounting_complete"] is False
    assert rows[0]["analysis_time_sec"] is None
    assert rows[0]["first_acceptance_observed"] is False
    assert rows[0]["restricted_trusted_work_to_first_acceptance_sec"] == 180.0
    assert rows[0]["controller_overhead_sec"] is None
    assert rows[0]["workload_wall_time_sec"] == failed.worker_audit.wall_time_sec
    summary = _summary(rows, comparisons=[], failure_penalty_sec=60.0)
    assert summary["infrastructure_failure_count"] == 1
    assert summary["physical_accounting_incomplete_count"] == 1


def test_aggregate_recognizes_structural_rhs_incompatibility_blocker() -> None:
    result = SimpleNamespace(
        public_cards=[
            SimpleNamespace(
                rhs_compatibility_status="unknown",
                action_capabilities={
                    "pre_execution_blockers": [
                        "no_effective_legal_solver_preconditioner_pair",
                        "structural_rhs_inconsistent",
                    ]
                },
            )
        ]
    )

    assert _rhs_compatibility_status(result) == "inconsistent"


def test_expert_prior_is_separate_from_arm_instruction_and_capability_filtered() -> None:
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    assert _arm_instruction("one_shot", prompt_condition="direct") is None
    assert _arm_instruction("one_shot", prompt_condition="expert_guided") is None


def test_lifecycle_provider_arms_resolve_to_expert_guided_prompt() -> None:
    assert resolve_live_prompt_condition(
        {
            "expert_prior_condition": "expert_guided_for_provider_arms",
            "expert_prior_enabled": True,
        }
    ) == "expert_guided"


def test_live_prompt_condition_rejects_unknown_frozen_value() -> None:
    with pytest.raises(ValueError, match="expert_prior_condition must be"):
        resolve_live_prompt_condition({"expert_prior_condition": "unknown"})


def test_matched_rq1_arms_share_one_method_instruction() -> None:
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    instructions = {
        _arm_instruction(
            arm,
            prompt_condition="expert_guided",
            comparison_protocol="rq1_matched_feedback_v2",
        )
        for arm in {
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_sequential",
            "structured_free_parent",
        }
    }
    assert len(instructions) == 1
    instruction = next(iter(instructions))
    assert instruction is not None
    assert "Use only the public decision state" in instruction
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=1,
        remaining_executions=1,
    )
    direct = formal_messages(card, expert_prior_enabled=False)[0].content
    expert = formal_messages(card, expert_prior_enabled=True)[0].content
    assert "Frozen Expert Prior" not in direct
    assert "Frozen Expert Prior" in expert
    assert "not legal action fields" in expert


def test_teacher_joint_expert_prompt_preserves_arm_instruction() -> None:
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    expert = _arm_instruction(
        "rq3q_joint_independent_best_of_n",
        prompt_condition="expert_guided",
    )
    assert expert is not None
    assert "Each proposal is independent" in expert
    direct = _arm_instruction(
        "rq3q_joint_independent_best_of_n",
        prompt_condition="direct",
    )
    assert expert == direct


def test_structured_agent_instruction_requires_global_local_search_without_rescue() -> None:
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    instruction = _arm_instruction(
        "structured_free_parent",
        prompt_condition="direct",
    )

    assert instruction is not None
    assert "global branch" in instruction
    assert "local repair" in instruction
    assert "untried legal pair" in instruction
    assert "last remaining slot" in instruction
    assert "highest-feasibility revision" in instruction
    assert "rather than mechanically" in instruction
    assert "never as an automatic fallback" in instruction
    assert "retrieved" not in instruction.lower()


def test_f2_campaign_holds_parent_fixed_and_branches_feedback_only() -> None:
    contract = _s_contract(proposal_budget=2, execution_budget=2).model_copy(
        update={"per_action_timeout_sec": 1e-9}
    )
    workload = FormalWorkload(
        workload_id="private-f2",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    def child_factory(_arm_id: str):
        return ScriptedFormalProposer(responses=[_action_json(solver="gmres")])

    placebo = {
        "accepted": False,
        "failure_label": "timeout",
        "true_relative_residual": 1.0,
        "residual_ratio_to_target": 1e8,
        "setup_time_sec": 0.0,
        "solve_time_sec": 0.1,
        "verify_time_sec": 0.0,
        "peak_rss_bytes": 100,
    }
    campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=child_factory,
        placebo_public_result=placebo,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert set(campaign.arm_results) == {
        "fixed_parent",
        "f2_none",
        "f2_scalar",
        "f2_structured",
        "f2_placebo_structured",
    }
    assert campaign.integrity_violations == []
    assert campaign.fixed_parent_artifact is not None
    assert campaign.fixed_parent_artifact.status == "frozen"
    assert len(campaign.fixed_parent_artifact.artifact_sha256) == 64
    assert campaign.rq2_analysis is not None
    assert campaign.rq2_analysis.primary_endpoint == "child_trusted_acceptance"
    assert campaign.rq2_analysis.primary_effect_measure == "paired_risk_difference"
    assert {row.arm_id for row in campaign.rq2_analysis.children} == {
        "f2_none",
        "f2_scalar",
        "f2_structured",
        "f2_placebo_structured",
    }
    parent = campaign.arm_results["fixed_parent"][0].result
    assert parent is not None
    assert parent.terminal_feedback["failure_label"] == "timeout"
    parent_proposal = parent.private_proposals[0].proposal
    assert parent_proposal.action is not None
    expected_parent_action = {
        key: value
        for key, value in parent_proposal.action.model_dump(mode="json", exclude_none=True).items()
        if value not in (None, {}, [])
    }
    expected_parent_lifecycle = parent_proposal.lifecycle.model_dump(mode="json", exclude_none=True)
    structured = campaign.arm_results["f2_structured"][0].result
    assert structured is not None
    intervention = structured.public_cards[0].public_history[0]["feedback_intervention"]
    assert intervention["failure_label"].strip() == "timeout"
    assert intervention["solve_time_sec"].strip() != "NA"
    scalar = campaign.arm_results["f2_scalar"][0].result
    assert scalar is not None
    assert set(
        scalar.public_cards[0].public_history[0]["feedback_intervention"]
    ) == {
        "accepted",
        "true_relative_residual",
        "achieved_coverage",
        "runtime_sec",
        "peak_rss_bytes",
    }
    assert all(
        row.child_numerical_cost_sec is None
        or row.child_numerical_cost_sec >= 0.0
        for row in campaign.rq2_analysis.children
    )

    child_prompt_histories = {}
    for arm_id in (
        "f2_none",
        "f2_scalar",
        "f2_structured",
        "f2_placebo_structured",
    ):
        child = campaign.arm_results[arm_id][0].result
        assert child is not None
        history = compact_prompt_payload(child.public_cards[0])["atsolver_memory"][
            "current_unit_history"
        ][0]
        child_prompt_histories[arm_id] = history
        assert history["action"] == expected_parent_action
        assert history["lifecycle"] == expected_parent_lifecycle

    parent_contexts = {
        json.dumps(
            {
                "action": history["action"],
                "lifecycle": history["lifecycle"],
            },
            sort_keys=True,
        )
        for history in child_prompt_histories.values()
    }
    assert len(parent_contexts) == 1
    assert len(
        {
            json.dumps(history["feedback_intervention"], sort_keys=True)
            for history in child_prompt_histories.values()
        }
    ) == 4


def test_f2_prespecified_parent_success_is_ineligible_not_protocol_violation() -> None:
    workload = FormalWorkload(
        workload_id="private-f2-accepted-parent",
        contract=_s_contract(proposal_budget=2, execution_budget=2),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-accepted-parent",
        protocol_sha256="a" * 64,
        workload=workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=lambda _arm_id: ScriptedFormalProposer(responses=[_action_json()]),
        placebo_public_result={"accepted": False, "failure_label": "timeout"},
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )

    assert set(campaign.arm_results) == {"fixed_parent"}
    assert campaign.integrity_violations == []
    assert campaign.eligibility_status == "ineligible"
    assert campaign.eligibility_reason == "prespecified_parent_satisfied_contract"


def test_f2_trusted_terminal_parent_is_ineligible() -> None:
    assert (
        _fixed_parent_ineligibility_reason(
            parent_satisfied=False,
            trusted_outcome={"stop_recommended": True},
        )
        == "prespecified_parent_trusted_terminal"
    )
    assert (
        _fixed_parent_ineligibility_reason(
            parent_satisfied=False,
            trusted_outcome={"stop_recommended": False},
        )
        is None
    )


def test_f2_placebo_bank_uses_real_disjoint_failure_and_rebinds_plan(tmp_path) -> None:
    source_workload = FormalWorkload(
        workload_id="private-placebo-source",
        contract=_s_contract(proposal_budget=2, execution_budget=2).model_copy(
            update={"per_action_timeout_sec": 1e-9}
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["1" * 64],
    )
    source_campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-placebo-source",
        protocol_sha256="a" * 64,
        workload=source_workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=lambda _arm_id: ScriptedFormalProposer(responses=[_action_json()]),
        placebo_public_result={"accepted": False, "failure_label": "timeout"},
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    write_formal_campaign(source_campaign, tmp_path / "source")
    bank = build_placebo_bank(campaign_root=tmp_path, bank_id="unit-placebo-bank")
    assert verify_placebo_bank(bank)
    assert bank.records[0].source_provenance_sha256 == "1" * 64

    evaluation_workload = FormalWorkload(
        workload_id="private-evaluation",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["2" * 64],
    )
    fixed = parse_formal_proposal(_action_json()).proposal
    assert fixed is not None
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-evaluation-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[
                FormalWorkloadPlan(
                    workload=evaluation_workload,
                    research_questions=["RQ2_F2"],
                    fixed_action=fixed,
                )
            ],
            seeds=[0],
            analysis_revision="unit",
        )
    )
    attached_plan, count = attach_placebos_to_plan(plan=plan, bank=bank)
    attached = attached_plan.workloads[0]
    assert count == 1
    assert attached.placebo_source_provenance_sha256 is None
    assert attached.placebo_public_result is None
    assert attached_plan.evaluation_panel["placebo_bank_sha256"] == bank.bank_sha256
    assert attached_plan.evaluation_panel["placebo_selected_after_parent_artifact_freeze"]
    assert verify_campaign_plan(attached_plan)


def test_formal_f2_placebo_requires_split_group_disjointness(tmp_path) -> None:
    source_workload = FormalWorkload(
        workload_id="private-placebo-source",
        contract=_s_contract(proposal_budget=2, execution_budget=2).model_copy(
            update={"per_action_timeout_sec": 1e-9}
        ),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["1" * 64],
    )
    source_campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-placebo-source-block",
        protocol_sha256="a" * 64,
        workload=source_workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=lambda _arm_id: ScriptedFormalProposer(
            responses=[_action_json()]
        ),
        placebo_public_result={"accepted": False, "failure_label": "timeout"},
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    write_formal_campaign(source_campaign, tmp_path / "source")
    population = tmp_path / "population.json"
    population.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "benchmark_spec_sha256": "1" * 64,
                        "split": "experience_corpus",
                        "split_group": "a" * 64,
                    },
                    {
                        "benchmark_spec_sha256": "2" * 64,
                        "split": "formal_evaluation",
                        "split_group": "a" * 64,
                    },
                    {
                        "benchmark_spec_sha256": "3" * 64,
                        "split": "formal_evaluation",
                        "split_group": "b" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    bank = build_placebo_bank(
        campaign_root=tmp_path,
        bank_id="block-bound-placebo-bank",
        population_manifest=population,
    )
    assert bank.records[0].source_provenance_block_sha256 == "a" * 64

    fixed = parse_formal_proposal(_action_json()).proposal
    assert fixed is not None

    def plan_for(provenance: str) -> FormalCampaignPlan:
        workload = FormalWorkload(
            workload_id=f"evaluation-{provenance[0]}",
            contract=_s_contract(),
            case_specs=[list_smoke_suite()[0]],
            rhs_seeds=[0],
            provenance_sha256s=[provenance],
        )
        return bind_campaign_plan(
            FormalCampaignPlan(
                plan_id=f"unit-plan-{provenance[0]}",
                status="draft",
                purpose="formal_evaluation",
                protocol_sha256="a" * 64,
                provider=FormalProviderPlan(provider="scripted", model_id="unit"),
                workloads=[
                    FormalWorkloadPlan(
                        workload=workload,
                        research_questions=["RQ2_F2"],
                        fixed_action=fixed,
                    )
                ],
                seeds=[0],
                analysis_revision="unit",
            )
        )

    with pytest.raises(ValueError, match="no disjoint placebo record"):
        attach_placebos_to_plan(
            plan=plan_for("2" * 64),
            bank=bank,
            population_manifest=population,
        )
    attached, count = attach_placebos_to_plan(
        plan=plan_for("3" * 64),
        bank=bank,
        population_manifest=population,
    )
    assert count == 1
    assert attached.workloads[0].placebo_source_provenance_sha256 is None
    assert attached.workloads[0].placebo_public_result is None


def test_f2_selects_placebo_after_parent_freeze_with_exact_stage(tmp_path) -> None:
    contract = _s_contract(proposal_budget=2, execution_budget=2).model_copy(
        update={"per_action_timeout_sec": 1e-9}
    )
    source_workload = FormalWorkload(
        workload_id="private-stage-source",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["1" * 64],
    )
    source_campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-stage-source",
        protocol_sha256="a" * 64,
        workload=source_workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=lambda _arm_id: ScriptedFormalProposer(
            responses=[_action_json()]
        ),
        placebo_public_result={"accepted": False, "failure_label": "timeout"},
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    write_formal_campaign(source_campaign, tmp_path / "source")
    bank = build_placebo_bank(campaign_root=tmp_path, bank_id="stage-bank")

    evaluation_workload = source_workload.model_copy(
        update={
            "workload_id": "private-stage-evaluation",
            "provenance_sha256s": ["2" * 64],
        }
    )
    campaign = run_f2_fixed_parent_campaign(
        campaign_id="f2-stage-evaluation",
        protocol_sha256="a" * 64,
        workload=evaluation_workload,
        fixed_parent_response=_action_json(),
        child_proposer_factory=lambda _arm_id: ScriptedFormalProposer(
            responses=[_action_json()]
        ),
        placebo_public_result={},
        placebo_bank=bank,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )

    assert campaign.integrity_violations == []
    assert campaign.rq2_analysis is not None
    assert campaign.rq2_analysis.placebo_bank_sha256 == bank.bank_sha256
    selected = next(
        record
        for record in bank.records
        if record.record_sha256 == campaign.rq2_analysis.placebo_record_sha256
    )
    assert selected.source_failure_stage == "solve"
    assert campaign.fixed_parent_artifact is not None
    assert (
        feedback_failure_stage(campaign.fixed_parent_artifact.trusted_outcome)
        == selected.source_failure_stage
    )


def test_contract_grid_expansion_is_hash_bound_and_factorial() -> None:
    workload = FormalWorkload(
        workload_id="private-contract-grid",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["3" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-contract-grid",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={"incumbent_noise_margin_policy": "calibrated"},
        )
    )
    calibration = {
        "status": "ready_for_review",
        **_v6_calibration_requirements(),
        "target_tolerances": [1e-6, 1e-8],
        "recommended_resource_conditions": [
            {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
            {"condition_id": "ram_constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 2.0},
            {"condition_id": "time_constrained", "peak_memory_bytes": 200, "per_action_timeout_sec": 0.5},
        ],
    }
    calibration["candidate_sha256"] = canonical_sha256(calibration)
    expanded = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    assert len(expanded.workloads) == 6
    assert {item.workload.contract.target_tolerance for item in expanded.workloads} == {1e-6, 1e-8}
    assert {item.workload.contract.peak_memory_bytes for item in expanded.workloads} == {100, 200}
    assert {item.workload.contract.incumbent_min_absolute_improvement_sec for item in expanded.workloads} == {
        0.002
    }
    assert {item.workload.contract.incumbent_min_relative_improvement for item in expanded.workloads} == {
        0.1
    }
    assert verify_campaign_plan(expanded)

    zero_margin_plan = bind_campaign_plan(
        plan.model_copy(
            update={
                "evaluation_panel": {"incumbent_noise_margin_policy": "disabled_zero"},
                "plan_sha256": None,
            }
        )
    )
    zero_margin_expanded = expand_plan_over_contract_grid(
        plan=zero_margin_plan, calibration=calibration
    )
    assert {
        item.workload.contract.incumbent_min_absolute_improvement_sec
        for item in zero_margin_expanded.workloads
    } == {0.0}
    assert {
        item.workload.contract.incumbent_min_relative_improvement
        for item in zero_margin_expanded.workloads
    } == {0.0}
    assert zero_margin_expanded.evaluation_panel["effective_incumbent_noise_margin"] == {
        "absolute_improvement_sec": 0.0,
        "relative_improvement_fraction": 0.0,
    }
    assert (
        zero_margin_expanded.evaluation_panel[
            "calibrated_incumbent_noise_margin_is_diagnostic_only"
        ]
        is True
    )

    for invalid_policy in (None, "automatic"):
        invalid_plan = bind_campaign_plan(
            plan.model_copy(
                update={
                    "evaluation_panel": (
                        {}
                        if invalid_policy is None
                        else {"incumbent_noise_margin_policy": invalid_policy}
                    ),
                    "plan_sha256": None,
                }
            )
        )
        with pytest.raises(ValueError, match="must explicitly set"):
            expand_plan_over_contract_grid(plan=invalid_plan, calibration=calibration)


def test_development_binding_plan_is_three_condition_and_non_claim_eligible() -> None:
    workload = FormalWorkload(
        workload_id="private-binding-grid",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["7" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-binding-grid",
            status="draft",
            purpose="development_pilot",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={"incumbent_noise_margin_policy": "disabled_zero"},
        )
    )
    calibration = {
        "status": "ready_for_review",
        **_v6_calibration_requirements(),
        "target_tolerances": [1e-6, 1e-8],
        "recommended_resource_conditions": [
            {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
            {"condition_id": "ram_constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 2.0},
            {"condition_id": "time_constrained", "peak_memory_bytes": 200, "per_action_timeout_sec": 0.5},
        ],
    }
    calibration["candidate_sha256"] = canonical_sha256(calibration)
    expanded = expand_development_binding_plan(plan=plan, calibration=calibration)
    assert len(expanded.workloads) == 3
    assert expanded.rq1_arms == [
        "package_default",
        "one_shot",
        "fixed_gmres_no_pc",
        "expert_rules",
        "random_legal_search",
    ]
    assert expanded.evaluation_panel["claim_eligible"] is False
    assert all("::binding::" in row.workload.workload_id for row in expanded.workloads)
    assert verify_campaign_plan(expanded)


def test_contract_binding_summary_counts_only_resource_failures() -> None:
    summary = _condition_summary(
        [
            {"ram_rejected": False, "time_rejected": False},
            {"ram_rejected": True, "time_rejected": False},
            {"ram_rejected": False, "time_rejected": True},
            {"ram_rejected": False, "time_rejected": False},
        ]
    )
    assert summary["execution_count"] == 4
    assert summary["ram_rejection_rate"] == pytest.approx(0.25)
    assert summary["time_rejection_rate"] == pytest.approx(0.25)


def test_contract_binding_uses_frozen_measurement_scope_not_only_failure_label() -> None:
    contract = SimpleNamespace(
        memory_contract_scope="incremental_numerical_rss",
        peak_memory_bytes=100,
        time_contract_scope="numerical_lifecycle",
        per_action_timeout_sec=0.1,
    )
    execution = SimpleNamespace(
        failure_label="timeout",
        incremental_peak_rss_bytes=101,
        memory_estimate_bytes=1,
        peak_rss_bytes=1,
        action_worker_timed_out=False,
        action_worker_numerical_time_sec=0.11,
        action_worker_wall_time_sec=0.01,
    )
    assert _ram_rejected(execution, contract)
    assert _time_rejected(execution, contract)


def test_development_plan_exclusion_uses_private_provenance(tmp_path) -> None:
    path = tmp_path / "old_plan.json"
    path.write_text(
        json.dumps(
            {
                "workloads": [
                    {"workload": {"provenance_sha256s": ["a" * 64, "b" * 64]}},
                    {"workload": {"provenance_sha256s": ["b" * 64, "c" * 64]}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert _excluded_provenance([path]) == {"a" * 64, "b" * 64, "c" * 64}


def test_incumbent_margin_is_calibrated_only_from_repeated_development_retiming(tmp_path) -> None:
    summaries = [
        {
            "median_deployment_time_sec": 0.1 + index * 0.01,
            "median_ci_low_sec": 0.095 + index * 0.01,
            "median_ci_high_sec": 0.105 + index * 0.01,
        }
        for index in range(8)
    ]
    payload = {"mode": "feasible", "repeat_count": 7, "summary": summaries}
    payload["retiming_sha256"] = canonical_sha256(payload)
    path = tmp_path / "development_retiming.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    calibrated = _calibrate_incumbent_margin(path, minimum_groups=8)
    assert calibrated["status"] == "candidate"
    assert calibrated["group_count"] == 8
    assert calibrated["absolute_improvement_sec"] == pytest.approx(0.005)
    assert 0.0 < calibrated["relative_improvement_fraction"] < 0.1

    payload["repeat_count"] = 3
    payload["retiming_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "retiming_sha256"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    blocked = _calibrate_incumbent_margin(path, minimum_groups=8)
    assert blocked["status"] == "blocked"
    assert blocked["blocking_reason"] == "fewer_than_five_fresh_worker_repeats"


def test_native_calibration_uses_retained_rss_for_retained_memory_contract() -> None:
    execution = SimpleNamespace(
        incremental_peak_rss_bytes=11,
        memory_estimate_bytes=22,
        retained_rss_bytes=33,
        peak_rss_bytes=44,
    )

    assert _memory_observation(execution, "incremental_numerical_rss") == 11
    assert _memory_observation(execution, "estimated_numerical_bytes") == 22
    assert _memory_observation(execution, "workload_retained_rss") == 33
    assert _memory_observation(execution, "process_peak_rss") == 44


def test_calibration_uses_native_persistent_worker_dispatch_overhead() -> None:
    execution = SimpleNamespace(
        action_worker_startup_time_sec=None,
        action_worker_wall_time_sec=0.125,
        action_worker_numerical_time_sec=0.125,
    )

    assert _next_execution_overhead_observation(execution) == 0.0


def test_calibration_prefers_measured_fresh_worker_startup() -> None:
    execution = SimpleNamespace(
        action_worker_startup_time_sec=0.04,
        action_worker_wall_time_sec=0.125,
        action_worker_numerical_time_sec=0.1,
    )

    assert _next_execution_overhead_observation(execution) == pytest.approx(0.04)


def test_contract_grid_expansion_uses_prespecified_sensitivity_panel() -> None:
    first = FormalWorkload(
        workload_id="sensitivity-first",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["3" * 64],
    )
    second = first.model_copy(
        update={"workload_id": "canonical-only", "provenance_sha256s": ["4" * 64]}
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-scoped-contract-grid",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[
                FormalWorkloadPlan(workload=first, research_questions=["RQ1"]),
                FormalWorkloadPlan(workload=second, research_questions=["RQ1"]),
            ],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={
                "contract_sensitivity_workload_ids": ["sensitivity-first"],
                "incumbent_noise_margin_policy": "disabled_zero",
            },
        )
    )
    calibration = {
        "status": "ready_for_review",
        **_v6_calibration_requirements(),
        "target_tolerances": [1e-6, 1e-8],
        "recommended_resource_conditions": [
            {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
            {"condition_id": "constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 1.0},
        ],
    }
    calibration["candidate_sha256"] = canonical_sha256(calibration)
    expanded = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    assert len(expanded.workloads) == 5
    assert sum(item.workload.workload_id.startswith("sensitivity-first") for item in expanded.workloads) == 4
    assert sum(item.workload.workload_id.startswith("canonical-only") for item in expanded.workloads) == 1
    estimate = estimate_campaign_cost(expanded)
    assert estimate["contract_grid_expanded"] is True


def test_external_appendix_prespecified_contract_is_budget_eligible_without_main_grid() -> None:
    workload = FormalWorkload(
        workload_id="appendix-stress",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["6" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-external-appendix",
            status="frozen",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(
                provider="minimax",
                model_id="unit",
                input_price_per_million_usd=0.3,
                output_price_per_million_usd=1.2,
                pricing_source="frozen unit price",
            ),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={
                "appendix_only": True,
                "main_protocol_modified": False,
                "selection_timing": "before every appendix provider or solver execution",
                "reporting_rule": "never pool appendix estimands into frozen main confirmatory estimands",
            },
        )
    )
    estimate = estimate_campaign_cost(plan)
    assert estimate["contract_grid_expanded"] is False
    assert estimate["appendix_contract_prespecified"] is True
    assert estimate["final_budget_eligible"] is True


def test_contract_grid_expansion_keeps_corpus_on_canonical_contract() -> None:
    workload = FormalWorkload(
        workload_id="corpus-canonical-only",
        contract=_s_contract(),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["5" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-corpus-contract-grid",
            status="draft",
            purpose="experience_corpus_build",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={"incumbent_noise_margin_policy": "disabled_zero"},
        )
    )
    calibration = {
        "status": "ready_for_review",
        **_v6_calibration_requirements(),
        "target_tolerances": [1e-6, 1e-8],
        "recommended_resource_conditions": [
            {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
            {"condition_id": "constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 1.0},
        ],
    }
    calibration["candidate_sha256"] = canonical_sha256(calibration)
    expanded = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    assert len(expanded.workloads) == 1
    assert expanded.workloads[0].workload.contract.target_tolerance == 1e-8
    assert expanded.workloads[0].workload.contract.peak_memory_bytes == 200
    assert expanded.workloads[0].workload.contract.per_action_timeout_sec == 2.0


def test_campaign_plan_sealing_binds_consistent_frozen_artifacts(tmp_path) -> None:
    contract = _s_contract().model_copy(
        update={"target_tolerance": 1e-8, "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0}
    )
    workload = FormalWorkload(
        workload_id="private-sealed-plan",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["8" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-sealed-plan",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit-model"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
            evaluation_panel={"incumbent_noise_margin_policy": "disabled_zero"},
        )
    )
    artifacts = {
        "population_manifest": seal_artifact(
            {
                "status": "frozen",
                "rows": [
                    {
                        "benchmark_spec_sha256": "8" * 64,
                        "split": "formal_evaluation",
                        "matrix_sha256": "9" * 64,
                        "rhs_sha256": "a" * 64,
                        "split_group": "unit-group",
                    }
                ],
                "split_leakage": [],
            }
        ),
        "contract_grid": seal_artifact(
            {
                "status": "frozen",
                "contracts": [{"regime": "S", "system_count": 1, "rhs_counts": [1]}],
                "target_tolerances": [1e-6, 1e-8],
                "coverage_thresholds": [1.0],
                "proposal_budgets": [2],
                "trusted_execution_budgets": [2],
                "recommended_resource_conditions": [
                    {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
                    {"condition_id": "constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 1.0},
                ],
            }
        ),
        "action_registry": seal_artifact(
            {
                "status": "frozen",
                "sentinel_passed": True,
                "solvers": ["cg", "gmres", "direct"],
                "preconditioners": ["none", "jacobi", "ilu"],
                "backends": ["scipy", "scipy_pyamg"],
            }
        ),
        "verifier_protocol": seal_artifact(
            {"status": "frozen", "tolerance_multiplier": 1.0, "original_system_validation": True}
        ),
        "arm_assignments": seal_artifact(
            {
                "status": "frozen",
                "arms": [
                    arm.model_dump(mode="json")
                    for arm in default_formal_arms(model_id="unit-model", seeds=[0], horizon=4)
                ],
            }
        ),
        "lifecycle_protocol": seal_artifact({"status": "frozen", "regime_S": "single"}),
        "analysis_plan": seal_artifact({"status": "frozen", "primary_estimands": ["coverage"]}),
    }
    calibration = {
        "status": "ready_for_review",
        **_v6_calibration_requirements(),
        "target_tolerances": [1e-6, 1e-8],
        "recommended_resource_conditions": [
            {"condition_id": "relaxed", "peak_memory_bytes": 200, "per_action_timeout_sec": 2.0},
            {"condition_id": "constrained", "peak_memory_bytes": 100, "per_action_timeout_sec": 1.0},
        ],
    }
    calibration["candidate_sha256"] = canonical_sha256(calibration)
    plan = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    approval_candidate_sha256 = "d" * 64
    governance = {
        "approval_record_candidate_sha256": approval_candidate_sha256,
    }
    artifacts = {
        name: seal_artifact(
            {
                **{
                    key: value
                    for key, value in payload.items()
                    if key != "artifact_sha256"
                },
                "governance": governance,
            }
        )
        for name, payload in artifacts.items()
    }
    cost_candidate_sha256 = "c" * 64
    artifacts["cost_upper_bound"] = seal_artifact(
        {
            "status": "frozen",
            "source_candidate_sha256": cost_candidate_sha256,
            "plan_sha256": plan.plan_sha256,
            "protocol_sha256": plan.protocol_sha256,
            "assigned_upper_bounds": estimate_campaign_cost(plan)["assigned_upper_bounds"],
            "provider_cost_upper_bound_usd": 0.0,
            "governance": governance,
        }
    )
    artifacts["approval_record"] = seal_artifact(
        {
            "status": "frozen",
            "source_candidate_sha256": approval_candidate_sha256,
            "decision": "approved",
            "approved_plan_sha256": plan.plan_sha256,
            "approved_protocol_sha256": plan.protocol_sha256,
            "approved_cost_candidate_sha256": cost_candidate_sha256,
            "governance": governance,
        }
    )
    for name, filename in {
        "population_manifest": "population_manifest.json",
        "contract_grid": "contract_grid.json",
        "action_registry": "action_registry.json",
        "verifier_protocol": "verifier_protocol.json",
        "arm_assignments": "arm_assignments.json",
        "lifecycle_protocol": "lifecycle_protocol.json",
        "analysis_plan": "analysis_plan.json",
        "cost_upper_bound": "cost_upper_bound.json",
        "approval_record": "approval_record.json",
    }.items():
        (tmp_path / filename).write_text(json.dumps(artifacts[name]), encoding="utf-8")
    sealed = seal_campaign_plan(
        plan=plan,
        artifacts=artifacts,
        output_path=tmp_path / "formal_campaign_plan.json",
    )
    assert sealed.status == "frozen"
    assert sealed.artifact_bindings is not None
    assert verify_campaign_plan(sealed)
    assert audit_frozen_campaign_plan(sealed, plan_path=tmp_path / "formal_campaign_plan.json") == []

    tampered = dict(artifacts["analysis_plan"])
    tampered["primary_estimands"] = ["tampered"]
    (tmp_path / "analysis_plan.json").write_text(json.dumps(tampered), encoding="utf-8")
    blockers = audit_frozen_campaign_plan(sealed, plan_path=tmp_path / "formal_campaign_plan.json")
    assert "bound_artifact_seal_invalid:analysis_plan.json" in blockers


def test_campaign_plan_consistency_rejects_contract_dimensions_outside_grid() -> None:
    contract = _s_contract().model_copy(
        update={
            "coverage_threshold": 0.5,
            "proposal_budget": 3,
            "trusted_execution_budget": 4,
        }
    )
    workload = FormalWorkload(
        workload_id="private-grid-mismatch",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["8" * 64],
    )
    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="unit-grid-mismatch",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256="a" * 64,
            provider=FormalProviderPlan(provider="scripted", model_id="unit-model"),
            workloads=[FormalWorkloadPlan(workload=workload, research_questions=["RQ1"])],
            seeds=[0],
            analysis_revision="unit",
        )
    )
    artifacts = {
        "population_manifest": {
            "rows": [{"benchmark_spec_sha256": "8" * 64, "split": "formal_evaluation"}]
        },
        "contract_grid": {
            "contracts": [{"regime": "M", "system_count": 1, "rhs_counts": [2]}],
            "shared": {
                "target_tolerances": [1e-8],
                "coverage_thresholds": [1.0],
                "proposal_budgets": [2],
                "trusted_execution_budgets": [2],
            },
        },
        "action_registry": {
            "solvers": ["cg", "gmres", "direct"],
            "preconditioners": ["none", "jacobi", "ilu"],
            "backends": ["scipy", "scipy_pyamg"],
        },
        "arm_assignments": {
            "arms": [
                arm.model_dump(mode="json")
                for arm in default_formal_arms(model_id="unit-model", seeds=[0], horizon=4)
            ]
        },
        "verifier_protocol": {
            "tolerance_multiplier": 1.0,
            "original_system_validation": True,
        },
    }
    violations = validate_plan_consistency(plan=plan, artifacts=artifacts)
    assert "workload_0:workload_shape_not_in_grid" in violations
    assert "workload_0:coverage_threshold_not_in_grid" in violations
    assert "workload_0:proposal_budget_not_in_grid" in violations
    assert "workload_0:execution_budget_not_in_grid" in violations


def test_rq4_frozen_corpus_is_hash_bound_disjoint_and_identity_free() -> None:
    action = parse_formal_proposal(_action_json()).proposal
    assert action is not None
    corpus = bind_frozen_corpus(
        FrozenExperienceCorpus(
            corpus_id="unit-corpus",
            source_population_sha256="9" * 64,
            source_protocol_sha256="a" * 64,
            cards=[
                _experience_card(
                    card_id="c1",
                    source_sha256="1" * 64,
                    block_sha256="a" * 64,
                    action=action,
                ),
                _experience_card(
                    card_id="c2",
                    source_sha256="2" * 64,
                    block_sha256="b" * 64,
                    action=action,
                    n_rows=1000,
                    nnz=5000,
                    spd_confidence="low",
                    zero_diagonal_count=4,
                ),
            ],
        )
    )
    payload = corpus.model_dump(mode="json")
    assert _verify_nullable_self_hash(payload, "corpus_sha256")
    assert not _verify_nullable_self_hash(
        {**payload, "corpus_id": "tampered"},
        "corpus_sha256",
    )
    assert audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s={"3" * 64},
        evaluation_provenance_block_sha256s={"c" * 64},
    ) == []
    assert audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s={"1" * 64},
        evaluation_provenance_block_sha256s={"c" * 64},
    ) == [
        "evaluation_provenance_overlap:1"
    ]
    assert audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s={"3" * 64},
        evaluation_provenance_block_sha256s={"a" * 64},
    ) == ["evaluation_provenance_block_overlap:1"]
    case = materialize_case(list_smoke_suite()[0])
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )
    compatible = retrieve_frozen_experience(
        corpus=corpus,
        query=card,
        condition="compatible",
        limit=1,
        seed=0,
    )
    irrelevant = retrieve_frozen_experience(
        corpus=corpus,
        query=card,
        condition="random_irrelevant",
        limit=1,
        seed=0,
    )
    assert compatible[0]["match_score"] >= irrelevant[0]["match_score"]
    assert "card_id" not in compatible[0]


def test_rq4_compatibility_filter_is_fail_closed_and_context_is_byte_matched() -> None:
    case = materialize_case(list_smoke_suite()[0])
    query = project_workload_card(
        profile=profile_matrix(case),
        contract=_s_contract(),
        remaining_proposals=2,
        remaining_executions=2,
    )
    direct = parse_formal_proposal(_action_json(solver="direct")).proposal
    cg = parse_formal_proposal(_action_json()).proposal
    assert direct is not None and cg is not None
    direct_card = _experience_card(
        card_id="direct-disallowed",
        source_sha256="1" * 64,
        block_sha256="a" * 64,
        action=direct,
    )
    weak_card = _experience_card(
        card_id="weak-tolerance",
        source_sha256="2" * 64,
        block_sha256="b" * 64,
        action=cg,
        target_tolerance=1e-4,
    )
    assert "direct_disallowed" in card_compatibility_violations(direct_card, query)
    assert "source_tolerance_weaker_than_query" in card_compatibility_violations(
        weak_card, query
    )

    compatible = [{"a": 1, "context_padding": "", "nested": {"x": 1}}]
    irrelevant = [{"a": 100000, "context_padding": "", "nested": {"x": 2}}]
    compatible, irrelevant, audit = balance_rq4_contexts(compatible, irrelevant)
    assert audit["exact_byte_match"] is True
    assert audit["matched_schema"] is True
    assert canonical_context_bytes(compatible) == canonical_context_bytes(irrelevant)


def test_rq3_m_and_q_campaigns_execute_prespecified_lifecycle_arms() -> None:
    m_contract = WorkloadContract(
        contract_id="rq3-m",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=4,
        trusted_execution_budget=4,
        allow_direct=False,
    )
    m_workload = FormalWorkload(
        workload_id="rq3-m-private",
        contract=m_contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )
    m_campaign = run_rq3_m_campaign(
        campaign_id="rq3-m-unit",
        protocol_sha256="a" * 64,
        workload=m_workload,
        fixed_action_response=_action_json_with_lifecycle(),
        lifecycle_proposer=ScriptedFormalProposer(
            responses=[_action_json_with_lifecycle(setup_operation="reuse_same_matrix")]
        ),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert set(m_campaign.arm_results) == {
        "rebuild_every_rhs",
        "library_default_reuse",
        "validated_setup_reuse",
        "lifecycle_aware",
    }
    assert all(summary.declared_proposal_budget == 1 for summary in m_campaign.summaries)
    assert all(summary.declared_trusted_execution_budget == 1 for summary in m_campaign.summaries)
    assert m_campaign.private_workloads[0].contract.proposal_budget == 1
    validated = m_campaign.arm_results["validated_setup_reuse"][0].result
    unchecked = m_campaign.arm_results["library_default_reuse"][0].result
    assert validated is not None and all(event.setup_validity_checked for event in validated.lifecycle_events)
    assert unchecked is not None and not any(event.setup_validity_checked for event in unchecked.lifecycle_events)
    assert set(m_campaign.arm_execution_order) == set(m_campaign.arm_results)

    q_contract = WorkloadContract(
        contract_id="rq3-q",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=4,
        trusted_execution_budget=4,
        allow_direct=False,
    )
    q_workload = FormalWorkload(
        workload_id="rq3-q-private",
        contract=q_contract,
        case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
        rhs_seeds=[0],
    )
    q_campaign = run_rq3_q_campaign(
        campaign_id="rq3-q-unit",
        protocol_sha256="a" * 64,
        workload=q_workload,
        fixed_action_response=_action_json_with_lifecycle(),
        policy_carryover_proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(setup_operation="rebuild"),
                _action_json_with_lifecycle(setup_operation="rebuild"),
            ]
        ),
        carryover_rebuild_proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(
                    initial_guess="zero",
                    setup_operation="rebuild",
                ),
                _action_json_with_lifecycle(
                    initial_guess="previous_verified_solution",
                    setup_operation="rebuild",
                ),
            ]
        ),
        prespecified_rebuild_rule="rebuild_each_system",
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert set(q_campaign.arm_results) == {
        "cold_static",
        "warm_start",
        "policy_carryover",
        "carryover_prespecified_rebuild",
    }
    assert all(summary.declared_proposal_budget == 2 for summary in q_campaign.summaries)
    assert all(summary.declared_trusted_execution_budget == 2 for summary in q_campaign.summaries)
    assert q_campaign.private_workloads[0].contract.proposal_budget == 2
    assert all(row[0].result is not None and row[0].result.satisfied for row in q_campaign.arm_results.values())
    cold = q_campaign.arm_results["cold_static"][0].result
    carryover = q_campaign.arm_results["policy_carryover"][0].result
    assert cold is not None and carryover is not None
    assert all(not card.public_history for card in cold.public_cards)
    assert not carryover.public_cards[0].public_history
    assert not carryover.public_cards[1].public_history
    assert carryover.public_cards[1].memory_state.prior_committed_policy is not None
    assert carryover.public_cards[1].memory_state.prior_committed_policy[
        "sequence_position"
    ] == 0
    assert "feedback" not in (
        carryover.public_cards[1].memory_state.prior_committed_policy or {}
    )
    assert all(
        event.setup_operation == "rebuild"
        for row in q_campaign.arm_results.values()
        for event in (row[0].result.lifecycle_events if row[0].result else [])
    )


def test_rq3_m_joint_tuning_matches_budget_and_only_structured_arm_sees_feedback() -> None:
    contract = WorkloadContract(
        contract_id="rq3-m-joint",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
    )
    workload = FormalWorkload(
        workload_id="rq3-m-joint-private",
        contract=contract,
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )

    def joint_factory(_arm: str) -> ScriptedFormalProposer:
        first = json.loads(_action_json_with_lifecycle(setup_operation="build"))
        first["action"]["maxiter"] = 300
        second = json.loads(_action_json_with_lifecycle(setup_operation="reuse_same_matrix"))
        second["action"]["maxiter"] = 600
        return ScriptedFormalProposer(responses=[json.dumps(first), json.dumps(second)])

    campaign = run_rq3_m_campaign(
        campaign_id="rq3-m-joint-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        fixed_action_response=_action_json_with_lifecycle(),
        lifecycle_proposer=ScriptedFormalProposer(
            responses=[_action_json_with_lifecycle(setup_operation="reuse_same_matrix")]
        ),
        joint_proposer_factory=joint_factory,
        joint_horizon=2,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert {"joint_independent_best_of_n", "joint_structured"} <= set(campaign.arm_results)
    summaries = {summary.arm_id: summary for summary in campaign.summaries}
    for arm in ("joint_independent_best_of_n", "joint_structured"):
        assert summaries[arm].declared_proposal_budget == 2
        assert summaries[arm].declared_trusted_execution_budget == 2
    independent = campaign.arm_results["joint_independent_best_of_n"][0].result
    structured = campaign.arm_results["joint_structured"][0].result
    assert independent is not None and structured is not None
    assert all(
        proposal.proposal_origin != "deterministic_anchor"
        for result in (independent, structured)
        for proposal in result.private_proposals
    )
    assert all(not card.public_history for card in independent.public_cards)
    assert not structured.public_cards[0].public_history
    assert structured.public_cards[1].public_history


def test_q_sequence_with_multiple_rhs_validates_every_system_rhs_pair() -> None:
    contract = WorkloadContract(
        contract_id="rq3-q-multi-rhs",
        regime="Q",
        system_count=2,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg"],
        admissible_preconditioners=["jacobi"],
        available_backends=["scipy"],
        proposal_budget=2,
        trusted_execution_budget=2,
        allow_direct=False,
    )
    workload = FormalWorkload(
        workload_id="rq3-q-multi-rhs-private",
        contract=contract,
        case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
        rhs_seeds=[0, 1],
    )
    result = run_formal_workload(
        run_id="rq3-q-multi-rhs-run",
        protocol_sha256="a" * 64,
        arm_id="cold_static",
        workload=workload,
        proposer=ScriptedFormalProposer(
            responses=[
                _action_json_with_lifecycle(setup_operation="rebuild"),
                _action_json_with_lifecycle(setup_operation="rebuild"),
            ]
        ),
        epsilon_b=1e-30,
    )
    assert result.satisfied
    assert len(result.accepted_action_sha256s) == 2
    assert len(result.member_feedback) == 4
    assert len(result.lifecycle_events) == 4
    assert [event.setup_operation for event in result.lifecycle_events] == [
        "rebuild",
        "reuse_same_matrix",
        "rebuild",
        "reuse_same_matrix",
    ]
    assert all(event.setup_validity_checked for event in result.lifecycle_events)
    assert result.terminal_feedback["achieved_coverage"] == pytest.approx(1.0)
    assert result.terminal_feedback["coverage_denominator_weight"] == pytest.approx(4.0)
    assert result.terminal_feedback["coverage_scope"] == "complete_q_sequence"


def test_q_sequence_rejects_rhs_seed_counts_that_do_not_cover_contract() -> None:
    contract = WorkloadContract(
        contract_id="rq3-q-bad-seeds",
        regime="Q",
        system_count=2,
        rhs_count=3,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        proposal_budget=1,
        trusted_execution_budget=1,
    )
    with pytest.raises(ValueError, match="rhs_count shared seeds"):
        FormalWorkload(
            workload_id="rq3-q-bad-seeds-private",
            contract=contract,
            case_specs=[list_smoke_suite()[0], list_smoke_suite()[0]],
            rhs_seeds=[0, 1],
        )


def test_rq4_campaign_blocks_overlap_and_runs_three_read_only_conditions() -> None:
    action = parse_formal_proposal(_action_json()).proposal
    assert action is not None
    corpus = bind_frozen_corpus(
        FrozenExperienceCorpus(
            corpus_id="rq4-unit",
            source_population_sha256="9" * 64,
            source_protocol_sha256="a" * 64,
            cards=[
                _experience_card(
                    card_id="memory-compatible",
                    source_sha256="1" * 64,
                    block_sha256="a" * 64,
                    action=action,
                ),
                _experience_card(
                    card_id="memory-irrelevant",
                    source_sha256="3" * 64,
                    block_sha256="b" * 64,
                    action=action,
                    n_rows=4096,
                    nnz=30000,
                    spd_confidence="low",
                    zero_diagonal_count=8,
                ),
                _experience_card(
                    card_id="memory-compatible-second",
                    source_sha256="6" * 64,
                    block_sha256="c" * 64,
                    action=action,
                    n_rows=96,
                    nnz=350,
                ),
                _experience_card(
                    card_id="memory-irrelevant-second",
                    source_sha256="7" * 64,
                    block_sha256="d" * 64,
                    action=action,
                    n_rows=8192,
                    nnz=70000,
                    spd_confidence="low",
                    zero_diagonal_count=16,
                ),
            ],
        )
    )
    workload = FormalWorkload(
        workload_id="rq4-private",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
    )

    def factory(_arm_id: str):
        return ScriptedFormalProposer(responses=[_action_json()])

    blocked = run_rq4_frozen_retrieval_campaign(
        campaign_id="rq4-blocked",
        protocol_sha256="a" * 64,
        workload=workload,
        corpus=corpus,
        evaluation_provenance_sha256s={"1" * 64},
        evaluation_provenance_block_sha256s={"f" * 64},
        proposer_factory=factory,
        retrieval_limit=2,
        seed=0,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert blocked.arm_results == {}
    assert blocked.integrity_violations == ["evaluation_provenance_overlap:1"]

    campaign = run_rq4_frozen_retrieval_campaign(
        campaign_id="rq4-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        corpus=corpus,
        evaluation_provenance_sha256s={"2" * 64},
        evaluation_provenance_block_sha256s={"f" * 64},
        proposer_factory=factory,
        retrieval_limit=2,
        seed=0,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert set(campaign.arm_results) == {"rq4_off", "rq4_compatible"}
    assert campaign.integrity_violations == []

    deployment = run_frozen_rag_deployment_campaign(
        campaign_id="rag-deployment-unit",
        protocol_sha256="a" * 64,
        workload=workload,
        corpus=corpus,
        query_provenance_sha256s={"2" * 64},
        query_provenance_block_sha256s={"f" * 64},
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        retrieval_limit=2,
        seed=0,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert set(deployment.arm_results) == {"rag_compatible_deployment"}
    assert deployment.evidence_tier == "development"
    assert deployment.eligibility_status == "ineligible"
    assert deployment.eligibility_reason == "single_arm_deployment_not_rq4_efficacy"

    blocked_deployment = run_frozen_rag_deployment_campaign(
        campaign_id="rag-deployment-blocked",
        protocol_sha256="a" * 64,
        workload=workload,
        corpus=corpus,
        query_provenance_sha256s={"2" * 64},
        query_provenance_block_sha256s={"f" * 64},
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        retrieval_limit=5,
        seed=0,
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    assert blocked_deployment.arm_results == {}
    assert blocked_deployment.integrity_violations == [
        "rag_deployment_insufficient_compatible_cards:4:5"
    ]


def test_formal_paired_statistics_penalize_missing_and_adjust_multiplicity() -> None:
    comparison = paired_comparison(
        arm_a="structured",
        arm_b="state_only",
        values_a={"w1": 1.0, "w2": 2.0, "w3": 3.0},
        values_b={"w1": 2.0, "w2": None, "w3": 1.0},
        failure_penalty=10.0,
        bootstrap_samples=200,
        seed=7,
    )
    assert comparison.unit_count == 3
    assert comparison.missing_penalized == 1
    assert comparison.mean_delta_b_minus_a == pytest.approx((1.0 + 8.0 - 2.0) / 3.0)
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["b"] == pytest.approx(0.08)
    assert adjusted["c"] == pytest.approx(0.5)


def test_paired_statistics_cluster_duplicate_cases_by_provenance_block() -> None:
    comparison = paired_comparison(
        arm_a="one_shot",
        arm_b="sequential",
        values_a={"duplicate-a": 2.0, "duplicate-b": 2.0, "independent": 4.0},
        values_b={"duplicate-a": 1.0, "duplicate-b": 1.5, "independent": 5.0},
        failure_penalty=10.0,
        bootstrap_samples=200,
        seed=3,
        cluster_by_unit={
            "duplicate-a": "shared-matrix",
            "duplicate-b": "shared-matrix",
            "independent": "independent-matrix",
        },
    )
    assert comparison.unit_count == 3
    assert comparison.resampling_block_count == 2
    assert comparison.inferential_unit == "workload"
    assert comparison.resampling_unit == "provenance_group->workload->repetition"
    assert comparison.nonparametric_test_unit == "workload"


def test_campaign_aggregation_preserves_repeated_seed_pairing_units() -> None:
    rows = []
    for seed, one_shot, sequential in ((0, 2.0, 1.0), (1, 4.0, 3.0)):
        campaign_id = f"formal-plan:workload-a:RQ1:seed{seed}"
        common = {
            "campaign_id": campaign_id,
            "workload_id": "workload-a",
            "repetition": 0,
            "research_question": "RQ1",
            "provenance_block_id": "shared-provenance",
            "satisfied": True,
            "peak_rss_fraction_of_budget": 0.5,
        }
        rows.extend(
            [
                {
                    **common,
                    "arm_id": "one_shot",
                    "best_verified_execution_time_sec": one_shot,
                    "trusted_execution_time_sec": one_shot,
                    "restricted_trusted_work_to_first_acceptance_sec": one_shot,
                    "time_to_first_verified_solution_sec": one_shot + 0.25,
                    "workload_wall_time_sec": one_shot + 0.5,
                },
                {
                    **common,
                    "arm_id": "state_only_sequential",
                    "best_verified_execution_time_sec": sequential,
                    "trusted_execution_time_sec": sequential,
                    "restricted_trusted_work_to_first_acceptance_sec": sequential,
                    "time_to_first_verified_solution_sec": sequential + 0.25,
                    "workload_wall_time_sec": sequential + 0.5,
                },
            ]
        )

    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=200,
        seed=9,
    )

    assert {row["estimand"] for row in comparisons} == {
        "coverage_at_budget",
        "selected_policy_deployment_time_sec",
        "trusted_search_execution_time_sec",
        "restricted_mean_trusted_work_to_first_acceptance_sec",
        "end_to_end_time_to_verified_solution_sec",
        "full_online_search_wall_time_sec",
        "peak_rss_fraction_of_budget",
    }
    deployment = next(
        row for row in comparisons if row["estimand"] == "selected_policy_deployment_time_sec"
    )
    assert deployment["unit_count"] == 1
    assert deployment["repetition_pair_count"] == 2
    assert deployment["resampling_block_count"] == 1
    assert deployment["mean_delta_b_minus_a"] == pytest.approx(-1.0)


def test_paired_comparisons_exclude_explicitly_not_applicable_units() -> None:
    rows = []
    for workload_id, package_applicable in (("direct-forbidden", False), ("direct-allowed", True)):
        common = {
            "campaign_id": f"formal-plan:{workload_id}:RQ1:seed0",
            "workload_id": workload_id,
            "repetition": 0,
            "research_question": "RQ1",
            "provenance_block_id": workload_id,
            "declared_proposal_budget": 1,
            "declared_trusted_execution_budget": 1,
            "peak_rss_fraction_of_budget": 0.5,
        }
        rows.append(
            {
                **common,
                "arm_id": "one_shot",
                "applicable": True,
                "satisfied": True,
                "best_verified_execution_time_sec": 2.0,
                "trusted_execution_time_sec": 2.0,
                "time_to_first_verified_solution_sec": 2.0,
                "workload_wall_time_sec": 2.0,
            }
        )
        rows.append(
            {
                **common,
                "arm_id": "package_default",
                "applicable": package_applicable,
                "satisfied": package_applicable,
                "best_verified_execution_time_sec": 1.0 if package_applicable else None,
                "trusted_execution_time_sec": 1.0 if package_applicable else None,
                "time_to_first_verified_solution_sec": 1.0 if package_applicable else None,
                "workload_wall_time_sec": 1.0 if package_applicable else 0.0,
            }
        )

    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=20,
        seed=0,
    )
    deployment = next(
        row for row in comparisons if row["estimand"] == "selected_policy_deployment_time_sec"
    )
    assert deployment["unit_count"] == 1
    assert deployment["missing_penalized"] == 0
    assert deployment["not_applicable_pair_excluded_count"] == 1
    assert deployment["mean_delta_b_minus_a"] == pytest.approx(-1.0)


def test_formal_comparisons_include_prespecified_causal_contrasts() -> None:
    arm_ids = {
        "one_shot",
        "independent_best_of_n",
        "state_only_sequential",
        "structured_free_parent",
        "fixed_gmres_no_pc",
    }
    rows = []
    for arm_id in arm_ids:
        budget = 1 if arm_id in {"one_shot", "fixed_gmres_no_pc"} else 4
        rows.append(
            {
                "campaign_id": "formal-plan:workload-a:RQ1:seed0",
                "workload_id": "workload-a",
                "repetition": 0,
                "research_question": "RQ1",
                "provenance_block_id": "matrix-a",
                "arm_id": arm_id,
                "declared_proposal_budget": budget,
                "declared_trusted_execution_budget": budget,
                "satisfied": True,
                "best_verified_execution_time_sec": 1.0,
                "trusted_execution_time_sec": 1.0,
                "time_to_first_verified_solution_sec": 1.0,
                "workload_wall_time_sec": 1.0,
                "peak_rss_fraction_of_budget": 0.5,
            }
        )
    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=20,
        seed=0,
    )
    primary_pairs = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] == "prespecified_primary"
    }
    assert primary_pairs == {
        ("independent_best_of_n", "structured_free_parent"),
    }
    reference_pairs = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] in {"resource_curve_reference", "budget_matched_reference"}
    }
    assert {
        ("fixed_gmres_no_pc", "independent_best_of_n"),
        ("fixed_gmres_no_pc", "state_only_sequential"),
        ("fixed_gmres_no_pc", "structured_free_parent"),
    } <= reference_pairs
    rq1_rows = [row for row in comparisons if row["research_question"] == "RQ1"]
    assert all(row["budget_matched"] for row in rq1_rows if row["contrast_role"] == "prespecified_primary")
    assert any(row["contrast_role"] == "resource_curve_reference" for row in rq1_rows)


def test_rq2_primary_is_structured_vs_scalar_only() -> None:
    rows = []
    for arm_id, satisfied in (
        ("f2_none", False),
        ("f2_scalar", False),
        ("f2_structured", True),
        ("f2_placebo_structured", False),
    ):
        rows.append(
            {
                "campaign_id": "rq2:workload-a:seed0",
                "workload_id": "workload-a",
                "repetition": 0,
                "research_question": "RQ2_F2",
                "provenance_block_id": "matrix-a",
                "arm_id": arm_id,
                "declared_proposal_budget": 1,
                "declared_trusted_execution_budget": 1,
                "satisfied": satisfied,
                "best_verified_execution_time_sec": 1.0 if satisfied else None,
                "trusted_execution_time_sec": 1.0,
                "time_to_first_verified_solution_sec": 1.0 if satisfied else None,
                "workload_wall_time_sec": 1.0,
                "peak_rss_fraction_of_budget": 0.5,
            }
        )

    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=20,
        seed=0,
    )
    primary = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] == "prespecified_primary"
    }
    secondary = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] == "prespecified_secondary"
    }
    assert primary == {("f2_scalar", "f2_structured")}
    assert {
        ("f2_none", "f2_structured"),
        ("f2_placebo_structured", "f2_structured"),
    } <= secondary


def test_only_teacher_prespecified_contrasts_are_primary() -> None:
    rq3m = _contrast_pairs(
        "RQ3_M",
        {
            "frozen_expert_break_even",
            "atsolver",
            "library_default_reuse",
            "validated_setup_reuse",
        },
        "frozen_expert_break_even",
    )
    assert {
        (arm_a, arm_b)
        for arm_a, arm_b, role in rq3m
        if role == "prespecified_primary"
    } == {("frozen_expert_break_even", "atsolver")}
    rq3q = _contrast_pairs(
        "RQ3_Q",
        {"cold_static", "warm_start", "carryover_prespecified_rebuild"},
        "cold_static",
    )
    c5q = _contrast_pairs(
        "RQ3_Q",
        {
            "cold_static",
            "carryover_prespecified_rebuild",
            "joint_structured",
        },
        "cold_static",
    )
    rq4 = _contrast_pairs("RQ4", {"rq4_off", "rq4_compatible"}, "rq4_off")
    assert not any(role == "prespecified_primary" for _, _, role in rq3q + rq4)
    assert any(role == "prespecified_secondary" for _, _, role in rq3q + rq4)
    assert {
        (arm_a, arm_b)
        for arm_a, arm_b, role in c5q
        if role == "prespecified_primary"
    } == {("carryover_prespecified_rebuild", "joint_structured")}


def test_formal_primary_comparison_rejects_budget_mismatch() -> None:
    rows = []
    for arm_id, budget in (("one_shot", 1), ("independent_best_of_n", 4), ("structured_free_parent", 3)):
        rows.append(
            {
                "campaign_id": "formal-plan:workload-a:RQ1:seed0",
                "workload_id": "workload-a",
                "repetition": 0,
                "research_question": "RQ1",
                "provenance_block_id": "matrix-a",
                "arm_id": arm_id,
                "declared_proposal_budget": budget,
                "declared_trusted_execution_budget": budget,
                "satisfied": True,
                "best_verified_execution_time_sec": 1.0,
                "trusted_execution_time_sec": 1.0,
                "time_to_first_verified_solution_sec": 1.0,
                "workload_wall_time_sec": 1.0,
                "peak_rss_fraction_of_budget": 0.5,
            }
        )
    with pytest.raises(ValueError, match="prespecified primary contrast is not budget matched"):
        _paired_comparisons(rows, failure_penalty_sec=10.0, bootstrap_samples=20, seed=0)


def test_development_comparison_labels_budget_mismatch_as_resource_curve() -> None:
    rows = []
    for arm_id, budget in (
        ("one_shot", 1),
        ("independent_best_of_n", 8),
        ("best_of_n_seeded_atsolver", 12),
    ):
        rows.append(
            {
                "campaign_id": "pilot:workload-a:RQ1:seed0",
                "workload_id": "workload-a",
                "repetition": 0,
                "research_question": "RQ1",
                "provenance_block_id": "matrix-a",
                "arm_id": arm_id,
                "declared_proposal_budget": budget,
                "declared_trusted_execution_budget": budget,
                "satisfied": True,
                "best_verified_execution_time_sec": 1.0,
                "trusted_execution_time_sec": 1.0,
                "time_to_first_verified_solution_sec": 1.0,
                "workload_wall_time_sec": 1.0,
                "peak_rss_fraction_of_budget": 0.5,
            }
        )

    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=20,
        seed=0,
        allow_unmatched_primary_diagnostics=True,
    )

    seeded = [
        row
        for row in comparisons
        if {row["arm_a"], row["arm_b"]}
        == {"independent_best_of_n", "best_of_n_seeded_atsolver"}
    ]
    assert seeded
    assert all(row["contrast_role"] == "resource_curve_reference" for row in seeded)
    assert all(not row["budget_matched"] for row in seeded)


def test_formal_comparison_matches_case_specific_budgets_by_unit() -> None:
    rows = []
    for workload_id, budget in (("workload-a", 2), ("workload-b", 3)):
        for arm_id in ("one_shot", "independent_best_of_n", "structured_free_parent"):
            arm_budget = 1 if arm_id == "one_shot" else budget
            rows.append(
                {
                    "campaign_id": f"formal-plan:{workload_id}:RQ1:seed0",
                    "workload_id": workload_id,
                    "repetition": 0,
                    "research_question": "RQ1",
                    "provenance_block_id": workload_id,
                    "arm_id": arm_id,
                    "declared_proposal_budget": arm_budget,
                    "declared_trusted_execution_budget": arm_budget,
                    "satisfied": True,
                    "best_verified_execution_time_sec": 1.0,
                    "trusted_execution_time_sec": 1.0,
                    "time_to_first_verified_solution_sec": 1.0,
                    "workload_wall_time_sec": 1.0,
                    "peak_rss_fraction_of_budget": 0.5,
                }
            )

    comparisons = _paired_comparisons(
        rows,
        failure_penalty_sec=10.0,
        bootstrap_samples=20,
        seed=0,
    )

    primary = [
        row
        for row in comparisons
        if row["contrast_role"] == "prespecified_primary"
    ]
    assert primary
    assert all(row["budget_matched"] for row in primary)
    assert all(row["budget_match_scope"] == "matched_unit" for row in primary)
    assert all(row["arm_a_declared_proposal_budget"] is None for row in primary)
    assert all(row["arm_a_declared_budget_values"] == [[2, 2], [3, 3]] for row in primary)
    assert all(row["arm_b_declared_budget_values"] == [[2, 2], [3, 3]] for row in primary)


def test_anchored_rq1_primary_contrasts_are_budget_matched() -> None:
    rows = []
    for arm_id in {
        "one_shot",
        "fixed_gmres_no_pc",
        "anchored_independent_best_of_n",
        "anchored_state_only_sequential",
        "anchored_structured",
    }:
        budget = 1 if arm_id in {"one_shot", "fixed_gmres_no_pc"} else 4
        rows.append(
            {
                "campaign_id": "v6:workload-a:RQ1:seed0",
                "workload_id": "workload-a",
                "repetition": 0,
                "research_question": "RQ1",
                "provenance_block_id": "matrix-a",
                "arm_id": arm_id,
                "declared_proposal_budget": budget,
                "declared_trusted_execution_budget": budget,
                "satisfied": True,
                "best_verified_execution_time_sec": 0.1,
                "trusted_execution_time_sec": 0.1,
                "time_to_first_verified_solution_sec": 0.2,
                "workload_wall_time_sec": 0.3,
                "peak_rss_fraction_of_budget": 0.5,
            }
        )
    comparisons = _paired_comparisons(
        rows, failure_penalty_sec=10.0, bootstrap_samples=20, seed=0
    )
    primary = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] == "prespecified_primary"
    }
    assert primary == set()
    secondary = {
        (row["arm_a"], row["arm_b"])
        for row in comparisons
        if row["contrast_role"] == "prespecified_secondary"
    }
    assert secondary == {
        ("anchored_independent_best_of_n", "anchored_state_only_sequential"),
        ("anchored_independent_best_of_n", "anchored_structured"),
        ("anchored_state_only_sequential", "anchored_structured"),
    }
    assert all(
        row["budget_matched"]
        for row in comparisons
        if row["contrast_role"] == "prespecified_primary"
    )


def test_deployment_horizon_is_accounting_not_extra_online_executions() -> None:
    rows = [
        {
            "research_question": "RQ1",
            "regime": "S",
            "target_tolerance": 1e-8,
            "memory_contract_scope": "incremental_numerical_rss",
            "peak_rss_budget_bytes": 1_000_000,
            "time_contract_scope": "numerical_lifecycle",
            "per_action_timeout_sec": 1.0,
            "workload_deadline_sec": 10.0,
            "allow_direct": False,
            "deployment_repetitions": 100,
            "satisfied": True,
            "best_verified_execution_time_sec": 0.01,
            "workload_wall_time_sec": 2.0,
            "trusted_execution_count": 3,
            "provider_cost_usd": 0.02,
            "input_tokens": 900,
            "output_tokens": 100,
        }
    ]
    _derive_deployment_horizon_costs(rows)
    row = rows[0]
    assert row["trusted_execution_count"] == 3
    assert row["selected_policy_deployment_total_sec"] == pytest.approx(1.0)
    assert row["adaptation_plus_deployment_total_sec"] == pytest.approx(3.0)
    assert row["amortized_total_time_per_deployment_sec"] == pytest.approx(0.03)
    assert row["provider_tokens_per_deployment"] == pytest.approx(10.0)


def test_confirmatory_comparisons_never_pool_resource_contracts() -> None:
    rows = []
    for memory_budget in (1_000_000, 2_000_000):
        for arm_id, value in (("fixed_gmres_no_pc", 1.0), ("anchored_structured", 0.5)):
            row = {
                "campaign_id": f"v6:w-{memory_budget}:RQ1:seed0",
                "workload_id": f"w-{memory_budget}",
                "repetition": 0,
                "research_question": "RQ1",
                "provenance_block_id": f"matrix-{memory_budget}",
                "arm_id": arm_id,
                "declared_proposal_budget": 1 if arm_id == "fixed_gmres_no_pc" else 4,
                "declared_trusted_execution_budget": 1 if arm_id == "fixed_gmres_no_pc" else 4,
                "satisfied": True,
                "best_verified_execution_time_sec": value,
                "trusted_execution_time_sec": value,
                "time_to_first_verified_solution_sec": value,
                "workload_wall_time_sec": value,
                "peak_rss_fraction_of_budget": 0.5,
                "regime": "S",
                "target_tolerance": 1e-8,
                "memory_contract_scope": "incremental_numerical_rss",
                "peak_rss_budget_bytes": memory_budget,
                "time_contract_scope": "numerical_lifecycle",
                "per_action_timeout_sec": 1.0,
                "workload_deadline_sec": 10.0,
                "allow_direct": False,
                "deployment_repetitions": 1,
            }
            row["analysis_stratum"] = _analysis_stratum(row)
            rows.append(row)
    comparisons = _stratified_paired_comparisons(
        rows, failure_penalty_sec=10.0, bootstrap_samples=20, seed=0
    )
    deployment = [
        row for row in comparisons if row["estimand"] == "selected_policy_deployment_time_sec"
    ]
    assert len(deployment) == 2
    assert {row["unit_count"] for row in deployment} == {1}
    assert len({row["analysis_stratum"] for row in deployment}) == 2


def test_selected_incumbent_retiming_reports_partial_reliability_separately() -> None:
    base = {
        "campaign_id": "campaign-a",
        "workload_id": "workload-a",
        "arm_id": "structured",
        "source_repetition": 0,
        "repeat_count": 7,
        "median_ci_low_sec": 0.09,
        "median_ci_high_sec": 0.11,
    }
    summaries = [
        {
            **base,
            "proposal_sha256": "unstable",
            "satisfied_count": 6,
            "median_deployment_time_sec": 0.05,
        },
        {
            **base,
            "proposal_sha256": "stable",
            "satisfied_count": 7,
            "median_deployment_time_sec": 0.1,
        },
    ]
    winners = _select_fresh_worker_winners(summaries, require_all_repeats=False)
    assert len(winners) == 1
    assert winners[0]["proposal_sha256"] == "unstable"
    assert winners[0]["deployment_reliability_rate"] == pytest.approx(6 / 7)


def test_oracle_retiming_can_require_all_repeats_to_succeed() -> None:
    base = {
        "campaign_id": "campaign-a",
        "workload_id": "workload-a",
        "arm_id": "structured",
        "source_repetition": 0,
        "repeat_count": 7,
        "median_ci_low_sec": 0.09,
        "median_ci_high_sec": 0.11,
    }
    summaries = [
        {**base, "proposal_sha256": "unstable", "satisfied_count": 6, "median_deployment_time_sec": 0.05},
        {**base, "proposal_sha256": "stable", "satisfied_count": 7, "median_deployment_time_sec": 0.1},
    ]
    winners = _select_fresh_worker_winners(summaries, require_all_repeats=True)
    assert len(winners) == 1
    assert winners[0]["proposal_sha256"] == "stable"


def test_selected_incumbent_retiming_binds_online_choice_not_fastest_search_timing() -> None:
    selected = SimpleNamespace(proposal_sha256="selected", proposal_index=1)
    faster_but_not_selected = SimpleNamespace(proposal_sha256="faster", proposal_index=2)
    duplicate_not_executed = SimpleNamespace(proposal_sha256="selected", proposal_index=3)
    result = SimpleNamespace(
        accepted_action_sha256="selected",
        private_proposals=[selected, faster_but_not_selected, duplicate_not_executed],
        run=SimpleNamespace(
            executions=[
                SimpleNamespace(accepted=True, source_proposal_index=1, action_sha256="selected"),
                SimpleNamespace(accepted=True, source_proposal_index=2, action_sha256="faster"),
            ]
        ),
    )

    assert _selected_private_proposals(result, mode="selected_incumbent") == [selected]
    assert _selected_private_proposals(result, mode="feasible") == [selected, faster_but_not_selected]


def test_selected_incumbent_retiming_replays_full_q_strategy_in_order() -> None:
    first = SimpleNamespace(proposal_sha256="first", proposal_index=0)
    rejected = SimpleNamespace(proposal_sha256="rejected", proposal_index=1)
    second = SimpleNamespace(proposal_sha256="second", proposal_index=2)
    result = SimpleNamespace(
        accepted_action_sha256="second",
        accepted_action_sha256s=["first", "second"],
        private_proposals=[first, rejected, second],
        run=SimpleNamespace(
            executions=[
                SimpleNamespace(accepted=True, source_proposal_index=0, action_sha256="first"),
                SimpleNamespace(
                    accepted=False,
                    source_proposal_index=1,
                    action_sha256="rejected",
                ),
                SimpleNamespace(accepted=True, source_proposal_index=2, action_sha256="second"),
            ]
        ),
    )

    assert _selected_private_proposals(result, mode="selected_incumbent") == [first, second]


def test_retiming_checkpoint_rejects_duplicate_or_unexpected_tasks(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint.jsonl"
    checkpoint.write_text(
        json.dumps({"task_sha256": "expected", "satisfied": True}) + "\n",
        encoding="utf-8",
    )
    assert set(_load_checkpoint(checkpoint, expected_task_sha256s={"expected"})) == {"expected"}

    checkpoint.write_text(
        "\n".join(
            [
                json.dumps({"task_sha256": "expected"}),
                json.dumps({"task_sha256": "expected"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate task"):
        _load_checkpoint(checkpoint, expected_task_sha256s={"expected"})


def test_aggregator_rejects_development_artifacts_by_default(tmp_path) -> None:
    workload = FormalWorkload(
        workload_id="private-development-only",
        contract=_s_contract(proposal_budget=1, execution_budget=1),
        case_specs=[list_smoke_suite()[0]],
        rhs_seeds=[0],
        provenance_sha256s=["4" * 64],
    )
    isolated = run_formal_workload_isolated(
        run_id="development-only",
        protocol_sha256="a" * 64,
        arm_id="one_shot",
        workload=workload,
        proposer=ScriptedFormalProposer(responses=[_action_json()]),
        epsilon_b=1e-30,
        worker_timeout_sec=10.0,
    )
    campaign = FormalCampaignResult(
        campaign_id="development-campaign",
        protocol_sha256="a" * 64,
        evidence_tier="development",
        arm_results={"one_shot": [isolated]},
        summaries=[],
        private_workloads=[workload],
    )
    input_dir = tmp_path / "campaigns"
    write_formal_campaign(campaign, input_dir / "development")
    population = tmp_path / "population.json"
    population_candidate = build_population_candidate(
        suite="smoke",
        repo_root=tmp_path,
    )
    candidate_sha256 = population_candidate.pop("candidate_sha256")
    population_candidate["status"] = "frozen"
    population_candidate["source_candidate_sha256"] = candidate_sha256
    frozen_population = seal_artifact(population_candidate)
    population.write_text(
        json.dumps(frozen_population),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-formal campaign artifact rejected"):
        aggregate_campaign_tree(
            input_dir=input_dir,
            output_dir=tmp_path / "aggregate",
            population_manifest=population,
            allow_development_artifacts=False,
            failure_penalty_sec=10.0,
            bootstrap_samples=200,
            seed=0,
        )


@pytest.mark.parametrize(
    ("arm_id", "initial_guess", "setup_operation"),
    [
        ("policy_carryover", "zero", "rebuild"),
        ("carryover_prespecified_rebuild", "previous_verified_solution", "rebuild"),
        ("rq3q_joint_independent_best_of_n", "zero", "rebuild"),
        ("rq3q_joint_structured", "previous_verified_solution", "rebuild"),
        ("lifecycle_aware", "zero", "reuse_same_matrix"),
        ("rq3m_joint_independent_best_of_n", "zero", "reuse_same_matrix"),
        ("rq3m_joint_structured", "zero", "reuse_same_matrix"),
    ],
)
def test_scripted_integrity_actions_respect_assigned_lifecycle(
    arm_id: str,
    initial_guess: str,
    setup_operation: str,
) -> None:
    parsed = parse_formal_proposal(_default_scripted_action(arm_id))
    assert parsed.status == "parsed"
    proposal = parsed.proposal
    assert proposal is not None
    assert proposal.kind == "action"
    assert proposal.lifecycle is not None
    assert proposal.lifecycle.initial_guess == initial_guess
    assert proposal.lifecycle.setup_operation == setup_operation


def test_preflight_rejects_undocumented_minimax_model_and_zero_temperature() -> None:
    valid = SimpleNamespace(
        provider=SimpleNamespace(
            provider="minimax",
            model_id="MiniMax-M2.7",
            temperature=0.01,
            request_seed_supported=False,
        )
    )
    undocumented = SimpleNamespace(
        provider=SimpleNamespace(
            provider="minimax",
            model_id="MiniMax-M3",
            temperature=0.01,
            request_seed_supported=False,
        )
    )
    zero_temperature = SimpleNamespace(
        provider=SimpleNamespace(
            provider="minimax",
            model_id="MiniMax-M2.7",
            temperature=0.0,
            request_seed_supported=False,
        )
    )
    openai_over_limit = SimpleNamespace(
        provider=SimpleNamespace(
            provider="minimax",
            model_id="MiniMax-M2.7",
            transport="openai_chat",
            max_completion_tokens=4096,
            temperature=0.01,
            request_seed_supported=False,
        )
    )
    anthropic_budget = SimpleNamespace(
        provider=SimpleNamespace(
            provider="minimax",
            model_id="MiniMax-M2.7",
            transport="anthropic_messages",
            max_completion_tokens=4096,
            temperature=0.01,
            request_seed_supported=False,
        )
    )
    assert _provider_settings_valid(valid)
    assert not _provider_settings_valid(undocumented)
    assert not _provider_settings_valid(zero_temperature)
    assert not _provider_settings_valid(openai_over_limit)
    assert _provider_settings_valid(anthropic_budget)

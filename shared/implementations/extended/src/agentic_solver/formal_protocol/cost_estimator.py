"""Outcome-blind assigned-work accounting for a formal campaign."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agentic_solver.formal_protocol.arm_selection import active_arms_or_default
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan, FormalWorkloadPlan


def estimate_campaign_cost(plan: FormalCampaignPlan) -> dict[str, Any]:
    """Count contract-assigned work without inventing provider-usage bounds."""
    totals: Counter[str] = Counter()
    by_rq: dict[str, Counter[str]] = {}
    for workload_plan in plan.workloads:
        for research_question in workload_plan.research_questions:
            counts = _assigned_counts(plan, workload_plan, research_question)
            bucket = by_rq.setdefault(research_question, Counter())
            bucket.update(counts)
            totals.update(counts)

    provider_calls = int(totals["provider_calls"])
    provider_wall = provider_calls * plan.provider.timeout_sec
    trusted_wall = float(totals["trusted_execution_opportunities"]) * max(
        (
            float(item.workload.contract.per_action_timeout_sec or 0.0)
            for item in plan.workloads
        ),
        default=0.0,
    )
    sensitivity_ids = set(plan.evaluation_panel.get("contract_sensitivity_workload_ids", []))
    expanded_base_ids = {
        item.workload.workload_id.split("::tau=", 1)[0]
        for item in plan.workloads
        if "::tau=" in item.workload.workload_id
    }
    contract_grid_expanded = bool(
        plan.evaluation_panel.get("contract_grid_expanded")
        and sensitivity_ids
        and sensitivity_ids <= expanded_base_ids
    )
    sensitivity_design = plan.evaluation_panel.get("sensitivity_design")
    accepted_sensitivity_designs = [
        {
            "design": "prespecified_one_factor_at_a_time_separate_plans",
            "repair_slack": [2, 4, 6],
            "best_of_n_width": [4, 8, 12],
            "frontier_width": [2, 4],
            "confirmatory_defaults": {
                "repair_slack": 4,
                "best_of_n_width": 8,
                "frontier_width": 2,
            },
            "pooling_rule": "never_pool_sensitivity_with_confirmatory",
        },
        {
            "design": "prespecified_one_factor_at_a_time_separate_plans",
            "repair_slack": [2, 3, 6],
            "best_of_n_width": [3, 6, 12],
            "frontier_width": [2, 3],
            "confirmatory_defaults": {
                "repair_slack": 3,
                "best_of_n_width": 3,
                "frontier_width": 2,
            },
            "pooling_rule": "never_pool_sensitivity_with_confirmatory",
        },
    ]
    separate_sensitivity_grid_prespecified = (
        sensitivity_design in accepted_sensitivity_designs
    )
    sensitivity_axis = plan.evaluation_panel.get("sensitivity_axis")
    sensitivity_value = plan.evaluation_panel.get("sensitivity_value")
    allowed_sensitivity_values = {
        "repair_slack": {2, 6},
        "best_of_n_width": {4, 12},
        "frontier_width": {4},
    }
    if plan.evaluation_panel.get("population_id") == "advisor-research-v1":
        allowed_sensitivity_values = {
            "repair_slack": {2, 6},
            "best_of_n_width": {6, 12},
            "frontier_width": {3},
        }
    individual_sensitivity_plan_prespecified = bool(
        plan.evaluation_panel.get("comparison_protocol")
        == "native_sensitivity_ofat_v1"
        and sensitivity_design == "prespecified_one_factor_at_a_time"
        and sensitivity_axis in allowed_sensitivity_values
        and sensitivity_value in allowed_sensitivity_values.get(sensitivity_axis, set())
        and plan.evaluation_panel.get("confirmatory_default") is False
        and plan.evaluation_panel.get("evidence_tier") == "diagnostic"
        and plan.evaluation_panel.get("result_pooling_rule")
        == "never_pool_sensitivity_with_confirmatory"
    )


    appendix_contract_prespecified = bool(
        plan.evaluation_panel.get("appendix_only")
        and plan.evaluation_panel.get("main_protocol_modified") is False
        and plan.evaluation_panel.get("selection_timing")
        == "before every appendix provider or solver execution"
        and plan.evaluation_panel.get("reporting_rule")
        == "never pool appendix estimands into frozen main confirmatory estimands"
    )
    secondary_compatibility_prespecified = bool(
        plan.evaluation_panel.get("evidence_tier") == "secondary_compatibility"
        and plan.evaluation_panel.get("claim_eligibility")
        == "secondary_only_never_confirmatory"
        and plan.evaluation_panel.get("appendix_only") is True
        and plan.evaluation_panel.get("main_protocol_modified") is False
        and plan.evaluation_panel.get("selection_timing")
        == "before every compatibility provider or solver execution"
        and plan.evaluation_panel.get("result_pooling_rule")
        == "never_pool_compatibility_with_primary"
    )
    tolerances = sorted({item.workload.contract.target_tolerance for item in plan.workloads})
    resource_conditions = sorted(
        {
            (
                item.workload.contract.peak_memory_bytes,
                item.workload.contract.per_action_timeout_sec,
            )
            for item in plan.workloads
        }
    )
    return {
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "status": plan.status,
        "repetition_count": len(plan.seeds),
        "registered_control_seeds": list(plan.seeds),
        "provider_request_seed_supported": plan.provider.request_seed_supported,
        "workload_descriptor_count": len(plan.workloads),
        "research_question_assignments": sum(len(item.research_questions) for item in plan.workloads),
        "assigned_upper_bounds": dict(sorted(totals.items())),
        "by_research_question": {key: dict(sorted(value.items())) for key, value in sorted(by_rq.items())},
        "provider_usage_accounting": "observed_provider_usage_only",
        "contract_grid_expanded": contract_grid_expanded,
        "separate_sensitivity_grid_prespecified": separate_sensitivity_grid_prespecified,
        "individual_sensitivity_plan_prespecified": (
            individual_sensitivity_plan_prespecified
        ),
        "appendix_contract_prespecified": appendix_contract_prespecified,
        "secondary_compatibility_prespecified": (
            secondary_compatibility_prespecified
        ),
        "observed_target_tolerances": tolerances,
        "observed_resource_conditions": [
            {"peak_memory_bytes": memory, "per_action_timeout_sec": timeout}
            for memory, timeout in resource_conditions
        ],
        "final_budget_eligible": bool(
            plan.status == "frozen"
            and (
                contract_grid_expanded
                or separate_sensitivity_grid_prespecified
                or individual_sensitivity_plan_prespecified
                or appendix_contract_prespecified
                or secondary_compatibility_prespecified
                or plan.purpose == "experience_corpus_build"
            )
        ),
        "conditional_upper_bound_notes": {
            "RQ2_F2": (
                "Four child provider calls and child executions are worst-case assignments. "
                "They occur only when the frozen parent fails; parent-success workloads remain "
                "reported as ineligible and consume no child opportunities."
            )
        },
        "wall_clock_serial_upper_bound_sec": provider_wall + trusted_wall,
        "interpretation": (
            "Assigned worst-case opportunities, not realized calls, tokens, provider cost, or runtime. "
            "Tokens and provider cost are reported only from observed provider usage. Pilot observations may set a "
            "preregistered power/runtime design, but formal outcomes must not alter the frozen population or arms. "
            "Main confirmatory evaluation requires either an embedded contract grid or separately "
            "prespecified non-pooled OFAT sensitivity plans; a separately prespecified, "
            "non-pooled external appendix may use its frozen stress contract; a disjoint experience-corpus "
            "build uses only the frozen canonical relaxed contract."
        ),
    }


def build_cost_upper_bound_candidate(
    plan: FormalCampaignPlan, *, assumed_input_tokens_per_provider_call: int
) -> dict[str, Any]:
    """Build a reviewable outcome-blind provider and assigned-work bound."""

    if assumed_input_tokens_per_provider_call < 1:
        raise ValueError("assumed input tokens per provider call must be positive")
    if plan.provider.input_price_per_million_usd is None or (
        plan.provider.output_price_per_million_usd is None
    ):
        raise ValueError("a formal cost bound requires frozen provider pricing")
    estimate = estimate_campaign_cost(plan)
    provider_calls = int(estimate["assigned_upper_bounds"].get("provider_calls", 0))
    input_tokens = provider_calls * assumed_input_tokens_per_provider_call
    output_tokens = provider_calls * int(plan.provider.max_completion_tokens)
    provider_cost = (
        input_tokens * float(plan.provider.input_price_per_million_usd)
        + output_tokens * float(plan.provider.output_price_per_million_usd)
    ) / 1_000_000.0
    payload = {
        "schema_version": "atsolver-formal-cost-upper-bound-v1",
        "status": "ready_for_review",
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "assigned_upper_bounds": estimate["assigned_upper_bounds"],
        "assumed_input_tokens_per_provider_call": assumed_input_tokens_per_provider_call,
        "max_output_tokens_per_provider_call": plan.provider.max_completion_tokens,
        "provider_call_upper_bound": provider_calls,
        "input_token_upper_bound": input_tokens,
        "output_token_upper_bound": output_tokens,
        "provider_cost_upper_bound_usd": provider_cost,
        "provider_pricing": {
            "input_price_per_million_usd": plan.provider.input_price_per_million_usd,
            "output_price_per_million_usd": plan.provider.output_price_per_million_usd,
            "pricing_source": plan.provider.pricing_source,
        },
        "interpretation": (
            "Outcome-blind planning bound over assigned provider calls. The reviewed input-token "
            "assumption is frozen before claim-bearing execution; observed usage remains separately logged."
        ),
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload


def verify_cost_upper_bound_candidate(
    payload: dict[str, Any], *, plan: FormalCampaignPlan
) -> list[str]:
    """Return blockers for a cost candidate that does not bind the exact plan."""

    blockers: list[str] = []
    observed = payload.get("candidate_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    if observed != canonical_sha256(unsigned):
        blockers.append("cost_upper_bound_candidate_hash_invalid")
        return blockers
    if payload.get("status") != "ready_for_review":
        blockers.append("cost_upper_bound_not_ready_for_review")
    if payload.get("plan_sha256") != plan.plan_sha256:
        blockers.append("cost_upper_bound_plan_mismatch")
    if payload.get("protocol_sha256") != plan.protocol_sha256:
        blockers.append("cost_upper_bound_protocol_mismatch")
    assumed = payload.get("assumed_input_tokens_per_provider_call")
    if not isinstance(assumed, int) or assumed < 1:
        blockers.append("cost_upper_bound_input_token_assumption_invalid")
        return blockers
    expected = build_cost_upper_bound_candidate(
        plan,
        assumed_input_tokens_per_provider_call=assumed,
    )
    for key in (
        "assigned_upper_bounds",
        "provider_call_upper_bound",
        "input_token_upper_bound",
        "output_token_upper_bound",
        "provider_cost_upper_bound_usd",
        "provider_pricing",
    ):
        if payload.get(key) != expected.get(key):
            blockers.append(f"cost_upper_bound_mismatch:{key}")
    return blockers


def _assigned_counts(
    plan: FormalCampaignPlan, workload_plan: FormalWorkloadPlan, research_question: str
) -> Counter[str]:
    contract = workload_plan.workload.contract
    horizon = plan.horizon
    backend_member_solves_override: int | None = None
    if research_question == "RQ1":
        arm_slots = {
            "one_shot": 1,
            "independent_best_of_n": plan.best_of_n_width,
            "state_only_sequential": horizon,
            "scalar_sequential": horizon,
            "structured_free_parent": horizon,
            "best_of_n_seeded_atsolver": plan.seeded_repair_protocol.proposals_per_unit,
            "package_default": 1,
            "scipy_sparse_direct_default": 1,
            "fixed_gmres_no_pc": 1,
            "expert_rules": 1,
            "random_legal_search": horizon,
            "anchored_independent_best_of_n": horizon,
            "anchored_state_only_sequential": horizon,
            "anchored_structured": horizon,
            "channel_C": 1,
            "channel_D": 1,
            "channel_E": 1,
            "channel_G": 1,
            "fixed_expert": horizon,
            "single_call": 1,
            "full": horizon,
            "scripted_ilu_k": 1,
            "no_rag": horizon,
            "knowledge": horizon,
            "knowledge_experience": horizon,
            "static_text": horizon,
            "knowledge_static_experience_control": horizon,
        }
        live_arms = {
            "one_shot",
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_sequential",
            "structured_free_parent",
            "best_of_n_seeded_atsolver",
            "channel_C",
            "channel_D",
            "channel_E",
            "channel_G",
            "single_call",
            "full",
            "no_rag",
            "knowledge",
            "knowledge_experience",
            "static_text",
            "knowledge_static_experience_control",
        }
        provider_calls = sum(
            max(0, arm_slots[arm] - 1)
            if arm.startswith("anchored_")
            else arm_slots[arm]
            if arm in live_arms
            else 0
            for arm in plan.rq1_arms
        )
        proposal_slots = sum(arm_slots[arm] for arm in plan.rq1_arms)
        executions = proposal_slots
    elif research_question == "RQ2_F2":
        provider_calls = 4
        proposal_slots = 5
        executions = 5
    elif research_question == "RQ3_M":
        active = active_arms_or_default(
            plan,
            research_question,
            default=[
                "package_default",
                "frozen_expert_break_even",
                "supervised_ranker",
                "model_based_search",
                "one_shot_lifecycle_aware",
                "atsolver",
                "rebuild_every_rhs",
            ],
        )
        arm_slots = {
            "package_default": 1,
            "fixed_gmres_no_pc": 1,
            "expert_rules": 1,
            "random_legal_search": horizon,
            "rebuild_every_rhs": 1,
            "library_default_reuse": 1,
            "validated_setup_reuse": 1,
            "lifecycle_aware": 1,
            "joint_one_shot": 1,
            "joint_independent_best_of_n": plan.best_of_n_width,
            "joint_structured": horizon,
            "joint_seeded_atsolver": plan.seeded_repair_protocol.proposals_per_unit,
            "native_setup_per_rhs": 1,
            "native_full_batch": 1,
            "native_full_batch_verified_rhs_warm_start": 1,
            "frozen_expert_break_even": horizon,
            "supervised_ranker": horizon,
            "model_based_search": horizon,
            "one_shot_lifecycle_aware": 1,
            "atsolver": horizon,
        }
        for arm in active:
            if arm.startswith("rq3m_portfolio_probe__"):
                arm_slots[arm] = 1
        live = {
            "lifecycle_aware",
            "joint_one_shot",
            "joint_independent_best_of_n",
            "joint_structured",
            "joint_seeded_atsolver",
            "one_shot_lifecycle_aware",
            "atsolver",
        }
        provider_calls = sum(arm_slots[arm] for arm in active if arm in live)
        proposal_slots = sum(arm_slots[arm] for arm in active)
        executions = proposal_slots
        backend_member_solves_override = sum(
            contract.rhs_count
            if arm
            in {
                "native_setup_per_rhs",
                "native_full_batch",
                "native_full_batch_verified_rhs_warm_start",
            }
            else arm_slots[arm] * contract.rhs_count
            for arm in active
        )
    elif research_question == "RQ3_Q":
        sequence_slots = contract.system_count
        active = active_arms_or_default(
            plan,
            research_question,
            default=[
                "cold_static",
                "warm_start",
                "policy_carryover",
                "carryover_prespecified_rebuild",
                "joint_independent_best_of_n",
                "joint_structured",
            ],
        )
        arm_slots = {
            "package_default": sequence_slots,
            "fixed_gmres_no_pc": sequence_slots,
            "expert_rules": sequence_slots,
            "random_legal_search": sequence_slots + horizon,
            "cold_static": sequence_slots,
            "warm_start": sequence_slots,
            "policy_carryover": sequence_slots,
            "carryover_prespecified_rebuild": sequence_slots,
            "cross_matrix_setup_reuse": sequence_slots,
            "setup_reuse_krylov_recycling": sequence_slots,
            "joint_one_shot": sequence_slots,
            "joint_independent_best_of_n": sequence_slots * plan.best_of_n_width,
            "joint_structured": sequence_slots + horizon,
            "joint_seeded_atsolver": (
                sequence_slots * plan.seeded_repair_protocol.proposals_per_unit
            ),
        }
        live = {
            "policy_carryover",
            "carryover_prespecified_rebuild",
            "joint_one_shot",
            "joint_independent_best_of_n",
            "joint_structured",
            "joint_seeded_atsolver",
        }
        provider_calls = sum(arm_slots[arm] for arm in active if arm in live)
        proposal_slots = sum(arm_slots[arm] for arm in active)
        executions = proposal_slots
    elif research_question == "RQ4":
        rag_arm_count = 2  # retrieval off and compatible frozen retrieval
        provider_calls = rag_arm_count * contract.proposal_budget
        proposal_slots = provider_calls
        executions = rag_arm_count * contract.trusted_execution_budget
    else:  # pragma: no cover - schema prevents unknown research questions.
        raise ValueError(f"unsupported research question: {research_question}")
    repetitions = len(plan.seeds)
    backend_members_per_execution = (
        contract.rhs_count if contract.regime in {"M", "Q"} else 1
    )
    backend_member_solves = (
        backend_member_solves_override
        if backend_member_solves_override is not None
        else executions * backend_members_per_execution
    )
    return Counter(
        {
            "campaigns": repetitions,
            "provider_calls": provider_calls * repetitions,
            "logical_proposal_slots": proposal_slots * repetitions,
            "trusted_execution_opportunities": executions * repetitions,
            "backend_member_solve_opportunities": backend_member_solves * repetitions,
        }
    )

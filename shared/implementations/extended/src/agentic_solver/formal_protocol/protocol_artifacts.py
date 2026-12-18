"""Plan-bound protocol artifacts for matched formal comparisons.

The executable plan is the authority for which arms are active.  This module
projects that plan into exact, reviewable action, provider, budget, and trusted
runtime declarations.  It does not add an action or alter runtime behavior.
"""

from __future__ import annotations

from typing import Any

from agentic_linear_solver.hypre_native_session_backend import _configuration_contract
from agentic_linear_solver.superlu_serial_session_backend import (
    _session_configuration_contract,
)
from agentic_solver.formal_protocol.arm_selection import (
    DEFAULT_RQ3_M_ARMS,
    DEFAULT_RQ3_Q_ARMS,
    active_arms_or_default,
)
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.formal_protocol.registry import default_formal_arms
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan


PROVIDER_BACKED_CONTROLLERS = {
    "one_shot",
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_feedback_sequential",
    "structured_free_parent_sequential",
    "best_of_n_seeded_atsolver",
    "anchored_independent_best_of_n",
    "anchored_state_only_sequential",
    "anchored_structured",
    "fixed_parent_feedback_intervention",
    "one_shot_lifecycle_aware",
    "atsolver",
    "joint_one_shot",
    "joint_independent_best_of_n",
    "joint_structured",
    "joint_seeded_atsolver",
    "policy_carryover",
    "carryover_prespecified_rebuild",
    "retrieval_conditioned_policy",
}

_RQ1_CONTROLLER = {
    "one_shot": "one_shot",
    "independent_best_of_n": "independent_best_of_n",
    "best_of_n_seeded_atsolver": "best_of_n_seeded_atsolver",
    "state_only_sequential": "state_only_sequential",
    "scalar_sequential": "scalar_feedback_sequential",
    "structured_free_parent": "structured_free_parent_sequential",
    "package_default": "package_default",
    "scipy_sparse_direct_default": "scipy_sparse_direct_default",
    "fixed_gmres_no_pc": "fixed_gmres_no_pc",
    "anchored_independent_best_of_n": "anchored_independent_best_of_n",
    "anchored_state_only_sequential": "anchored_state_only_sequential",
    "anchored_structured": "anchored_structured",
    "expert_rules": "expert_rules",
    "random_legal_search": "random_legal_search",
    # C2 channels all run the one-shot controller over the same numeric card.
    # They are one comparison whose arms differ in attached pixels, so mapping
    # them to different controllers would make them different systems.
    "channel_C": "one_shot",
    "channel_D": "one_shot",
    "channel_E": "one_shot",
    "channel_G": "one_shot",
    # C3 sweeps. fixed_expert is the deterministic rule, single_call the one-shot
    # model, full the structured sequential controller under a varying contract.
    "fixed_expert": "expert_rules",
    "single_call": "one_shot",
    "full": "structured_free_parent_sequential",
    "scripted_ilu_k": "package_default",
    # C4 retrieval arms are the structured controller with different retrieved
    # text, including the length-matched control that carries no guidance.
    "no_rag": "structured_free_parent_sequential",
    "knowledge": "structured_free_parent_sequential",
    "knowledge_experience": "structured_free_parent_sequential",
    "static_text": "structured_free_parent_sequential",
    "knowledge_static_experience_control": "structured_free_parent_sequential",
    # RQ2 projections hold the parent fixed and vary only what is shown.
    "no_outcome": "state_only_sequential",
    "scalar_feedback": "scalar_feedback_sequential",
    "structured_feedback": "structured_free_parent_sequential",
    "placebo_structured": "structured_free_parent_sequential",
}


def build_plan_action_registry(plan: FormalCampaignPlan) -> dict[str, Any]:
    """Return the exact numerical authority shared by every arm in ``plan``."""

    platforms = {
        item.workload.contract.execution_platform for item in plan.workloads
    }
    if platforms != {NATIVE_EXECUTION_PLATFORM}:
        raise ValueError(
            "plan-bound primary action registry requires only autopcg_native_v1"
        )
    backends = sorted(
        {
            backend
            for item in plan.workloads
            for backend in item.workload.contract.available_backends
        }
    )
    unsupported = set(backends) - {
        "hypre_native_session",
        "superlu_serial_session",
    }
    if unsupported:
        raise ValueError(f"unsupported native backends in plan: {sorted(unsupported)}")
    solvers = sorted(
        {
            solver
            for item in plan.workloads
            for solver in item.workload.contract.admissible_solvers
        }
    )
    preconditioners = sorted(
        {
            preconditioner
            for item in plan.workloads
            for preconditioner in item.workload.contract.admissible_preconditioners
        }
    )
    regimes = sorted(
        {item.workload.contract.regime for item in plan.workloads}
    )
    max_rhs = {
        regime: max(
            item.workload.contract.rhs_count
            for item in plan.workloads
            if item.workload.contract.regime == regime
        )
        for regime in regimes
    }
    backend_contracts: dict[str, Any] = {}
    if "hypre_native_session" in backends:
        backend_contracts["hypre_native_session"] = {
            "non_spd_configuration": _configuration_contract(trusted_spd=False),
            "trusted_spd_configuration": _configuration_contract(trusted_spd=True),
            "native_rhs_block_size": {"minimum": 1, "maximum": 1},
            "rhs_apply_mode": "repeated_scalar_apply",
        }
    if "superlu_serial_session" in backends:
        backend_contracts["superlu_serial_session"] = {
            "configuration": _session_configuration_contract(),
            "native_rhs_block_size": {
                "minimum": 1,
                "maximum": max(max_rhs.values()),
            },
            "rhs_apply_mode": "native_dense_block",
        }
    payload: dict[str, Any] = {
        "schema_version": "atsolver-plan-bound-native-action-registry-v1",
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "execution_platform": NATIVE_EXECUTION_PLATFORM,
        "backends": backends,
        "solvers": solvers,
        "preconditioners": preconditioners,
        "action_envelope": "NativeSolverConfigurationAction+FormalLifecycleIntent",
        "configuration_authority": "teacher_native_driver_exact_contracts",
        "backend_configuration_contracts": backend_contracts,
        "preprocessing_and_scaling_authority": {
            "hypre_native_session": (
                "no separate legacy scaling field; only teacher-driver configuration fields"
            ),
            "superlu_serial_session": (
                "equilibration and ordering are explicit backend configuration fields"
            ),
        },
        "regime_lifecycle_contracts": {
            regime: _regime_lifecycle_contract(regime, max_rhs=max_rhs[regime])
            for regime in regimes
        },
        "request_scoped_projection": (
            "contract, computed matrix evidence, backend capability, and retained trusted "
            "state may only narrow this frozen registry"
        ),
        "matched_arm_rule": (
            "every arm in the plan uses this action authority; controls may differ only in "
            "proposal policy or declared feedback visibility"
        ),
        "legacy_scipy_primary_assignment_forbidden": True,
    }
    payload["action_authority_sha256"] = canonical_sha256(payload)
    return payload


def build_plan_arm_assignments(
    plan: FormalCampaignPlan,
    *,
    action_authority_sha256: str,
    trusted_runtime_sha256: str,
) -> dict[str, Any]:
    """Return only the arms executable under one plan, with exact budgets."""

    provider = build_provider_protocol(plan)
    rows = _exact_arm_rows(plan)
    for row in rows:
        provider_backed = row["controller"] in PROVIDER_BACKED_CONTROLLERS
        row["provider_backed"] = provider_backed
        row["provider_protocol_sha256"] = (
            provider["provider_protocol_sha256"] if provider_backed else None
        )
        row["action_authority_sha256"] = action_authority_sha256
        row["trusted_runtime_sha256"] = trusted_runtime_sha256
        row["role"] = _arm_role(row)
        row["matched_group"] = _matched_group(row)
    payload: dict[str, Any] = {
        "schema_version": "atsolver-plan-bound-arm-assignments-v1",
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "exact_active_arms": True,
        "extra_arms_forbidden": True,
        "action_authority_sha256": action_authority_sha256,
        "trusted_runtime_sha256": trusted_runtime_sha256,
        "provider_protocol": provider,
        "arms": rows,
        "budget_rule": (
            "budgets are equal within each matched_group; one-step and accounting "
            "references remain explicitly separate"
        ),
    }
    payload["assignment_protocol_sha256"] = canonical_sha256(payload)
    return payload


def build_provider_protocol(plan: FormalCampaignPlan) -> dict[str, Any]:
    panel = plan.evaluation_panel
    expert_enabled = bool(panel.get("expert_prior_enabled", False))
    expert_hash = panel.get("expert_prior_sha256") if expert_enabled else None
    if expert_enabled and expert_hash != EXPERT_PRIOR_SOURCE_SHA256:
        raise ValueError("plan does not bind the current frozen Expert Prior")
    payload: dict[str, Any] = {
        "schema_version": "atsolver-matched-provider-protocol-v1",
        "provider": plan.provider.model_dump(mode="json"),
        "system_authority": "formal_messages_native_system_v1",
        "method_instruction_policy": (
            panel.get("matched_prompt_protocol")
            or f"comparison_protocol:{panel.get('comparison_protocol', 'unspecified')}"
        ),
        "expert_prior_condition": panel.get("expert_prior_condition", "direct"),
        "expert_prior_enabled": expert_enabled,
        "expert_prior_sha256": expert_hash,
        "tool_schema_policy": "request_scoped_native_branch_tools_v1",
        "one_typed_decision_per_provider_call": True,
        "free_text_or_multiple_actions_forbidden": True,
        "hidden_retry_or_fallback_forbidden": True,
    }
    payload["provider_protocol_sha256"] = canonical_sha256(payload)
    return payload


def build_trusted_runtime_protocol(plan: FormalCampaignPlan) -> dict[str, Any]:
    panel = plan.evaluation_panel
    resource_contracts = sorted(
        {
            (
                item.workload.contract.memory_contract_scope,
                item.workload.contract.time_contract_scope,
                item.workload.contract.peak_memory_bytes,
                item.workload.contract.per_action_timeout_sec,
                item.workload.contract.workload_deadline_sec,
            )
            for item in plan.workloads
        },
        key=repr,
    )
    payload: dict[str, Any] = {
        "schema_version": "atsolver-plan-bound-trusted-runtime-v1",
        "plan_id": plan.plan_id,
        "protocol_sha256": plan.protocol_sha256,
        "native_driver_binding": panel.get("native_driver_binding"),
        "gate_policy": "effective_public_constraints_and_native_action_gate_v1",
        "duplicate_rule": "behavior_authoritative_action_hash_v1",
        "stop_rule": "trusted_stop_admissibility_v1",
        "verifier_rule": "original_system_true_residual_coverage_resources_v1",
        "incumbent_rule": "verified_lowest_deployment_cost_within_contract_v1",
        "worker_timeout_sec": plan.worker_timeout_sec,
        "resource_contracts": [list(item) for item in resource_contracts],
        "proposal_charge_rule": "every provider decision_or_failure_is_charged_v1",
        "execution_charge_rule": "only_gate_authorized_worker_execution_is_charged_v1",
        "no_hidden_rescue": bool(panel.get("no_hidden_rescue", True)),
    }
    if payload["native_driver_binding"] is None:
        raise ValueError("native formal plan must bind the teacher native drivers")
    payload["trusted_runtime_sha256"] = canonical_sha256(payload)
    return payload


def expected_plan_arm_keys(plan: FormalCampaignPlan) -> set[tuple[str, str, int]]:
    """Canonical key set used by sealing to reject missing or extra arms."""

    return {
        (str(row["research_question"]), str(row["arm_id"]), int(row["seed"]))
        for row in _exact_arm_rows(plan)
    }


def _exact_arm_rows(plan: FormalCampaignPlan) -> list[dict[str, Any]]:
    questions = {
        question
        for item in plan.workloads
        for question in item.research_questions
    }
    broad = default_formal_arms(
        model_id=plan.provider.model_id,
        seeds=plan.seeds,
        horizon=plan.horizon,
        temperature=plan.provider.temperature,
        rq1_arms=plan.rq1_arms,
        best_of_n_width=plan.best_of_n_width,
        seeded_repair_protocol=plan.seeded_repair_protocol,
        include_seeded_atsolver=bool(
            plan.evaluation_panel.get("include_seeded_atsolver", False)
        ),
    )
    selected: list[dict[str, Any]] = []
    if "RQ1" in questions:
        contribution_arms = {
            "channel_C",
            "channel_D",
            "channel_E",
            "channel_G",
            "fixed_expert",
            "single_call",
            "full",
            "scripted_ilu_k",
            "no_rag",
            "knowledge",
            "knowledge_experience",
            "static_text",
            "knowledge_static_experience_control",
        }
        if set(plan.rq1_arms) & contribution_arms:
            if not set(plan.rq1_arms) <= contribution_arms:
                raise ValueError("contribution aliases cannot be mixed with core RQ1 arms")
            selected.extend(_contribution_rq1_rows(plan))
        else:
            controllers = {_RQ1_CONTROLLER[value] for value in plan.rq1_arms}
            selected.extend(
                arm.model_dump(mode="json")
                for arm in broad
                if arm.research_question == "RQ1" and arm.controller in controllers
            )
    if "RQ2_F2" in questions:
        for seed in plan.seeds:
            selected.append(
                {
                    "arm_id": f"f2_fixed_parent_seed{seed}",
                    "research_question": "RQ2_F2",
                    "controller": "fixed_parent_anchor",
                    "feedback_arm": None,
                    "history_visibility": "none",
                    "stopping_rule": "fixed_horizon",
                    "seed": seed,
                    "model_id": None,
                    "temperature": None,
                    "proposal_budget": 1,
                    "trusted_execution_budget": 1,
                }
            )
            for feedback in ("none", "scalar", "structured", "placebo_structured"):
                selected.append(
                    {
                        "arm_id": f"f2_{feedback}_seed{seed}",
                        "research_question": "RQ2_F2",
                        "controller": "fixed_parent_feedback_intervention",
                        "feedback_arm": feedback,
                        "history_visibility": "none",
                        "stopping_rule": "fixed_horizon",
                        "seed": seed,
                        "model_id": plan.provider.model_id,
                        "temperature": plan.provider.temperature,
                        "proposal_budget": 1,
                        "trusted_execution_budget": 1,
                    }
                )
    if "RQ3_M" in questions:
        active = set(
            active_arms_or_default(
                plan, "RQ3_M", default=DEFAULT_RQ3_M_ARMS
            )
        )
        selected.extend(
            arm.model_dump(mode="json")
            for arm in broad
            if arm.research_question == "RQ3_M" and arm.controller in active
        )
    if "RQ3_Q" in questions:
        active = set(
            active_arms_or_default(
                plan, "RQ3_Q", default=DEFAULT_RQ3_Q_ARMS
            )
        )
        selected.extend(
            arm.model_dump(mode="json")
            for arm in broad
            if arm.research_question == "RQ3_Q" and arm.controller in active
        )
    if "RQ4" in questions:
        selected.extend(
            arm.model_dump(mode="json")
            for arm in broad
            if arm.research_question == "RQ4"
            and arm.retrieval_condition in {"off", "compatible"}
        )
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for row in selected:
        key = (
            str(row["research_question"]),
            str(row["arm_id"]),
            int(row["seed"]),
        )
        if key in seen:
            raise ValueError(f"duplicate active arm assignment: {key}")
        seen.add(key)
        horizon = int(row.pop("horizon", row.get("proposal_budget", 1)))
        row.setdefault("proposal_budget", horizon)
        row.setdefault("trusted_execution_budget", horizon)
        if row["controller"] not in PROVIDER_BACKED_CONTROLLERS:
            row["model_id"] = None
            row["temperature"] = None
        normalized.append(row)
    return sorted(
        normalized,
        key=lambda row: (
            str(row["research_question"]),
            int(row["seed"]),
            str(row["arm_id"]),
        ),
    )


def _contribution_rq1_rows(plan: FormalCampaignPlan) -> list[dict[str, Any]]:
    """Keep contribution arm identity instead of collapsing controller aliases."""

    one_step = {
        "channel_C",
        "channel_D",
        "channel_E",
        "channel_G",
        "fixed_expert",
        "single_call",
        "scripted_ilu_k",
    }
    non_provider = {"fixed_expert", "scripted_ilu_k"}
    visibility = {
        "channel_C": "none",
        "channel_D": "none",
        "channel_E": "none",
        "channel_G": "none",
        "fixed_expert": "none",
        "single_call": "none",
        "scripted_ilu_k": "none",
        "full": "structured",
        "no_rag": "structured",
        "knowledge": "structured",
        "knowledge_experience": "structured",
        "static_text": "structured",
        "knowledge_static_experience_control": "structured",
    }
    rows: list[dict[str, Any]] = []
    for seed in plan.seeds:
        for arm in plan.rq1_arms:
            budget = 1 if arm in one_step else plan.horizon
            provider_backed = arm not in non_provider
            rows.append(
                {
                    "arm_id": f"rq1_{arm}_seed{seed}",
                    "research_question": "RQ1",
                    "controller": _RQ1_CONTROLLER[arm],
                    "feedback_arm": "structured" if visibility[arm] == "structured" else None,
                    "history_visibility": visibility[arm],
                    "stopping_rule": "fixed_horizon",
                    "seed": seed,
                    "model_id": plan.provider.model_id if provider_backed else None,
                    "temperature": plan.provider.temperature if provider_backed else None,
                    "proposal_budget": budget,
                    "trusted_execution_budget": budget,
                    "comparison_arm_alias": arm,
                }
            )
    return rows


def _regime_lifecycle_contract(regime: str, *, max_rhs: int) -> dict[str, Any]:
    if regime == "S":
        return {
            "initial_guess": ["zero"],
            "setup_operation": ["build"],
            "krylov_recycle_dimension": [0, 0],
            "rhs_per_setup": [1, 1],
            "candidate_state_isolation": True,
        }
    if regime == "M":
        return {
            "initial_guess": ["zero", "previous_verified_else_zero"],
            "setup_operation": ["build"],
            "krylov_recycle_dimension": [0, 0],
            "rhs_per_setup": [1, max_rhs],
            "hypre_native_rhs_block_size": [1, 1],
            "superlu_native_rhs_block_size": [1, max_rhs],
            "same_action_setup_reuse_only": True,
            "candidate_state_isolation": True,
            "verified_within_action_rhs_warm_start": True,
        }
    if regime == "Q":
        return {
            "initial_guess": ["zero", "previous_verified_solution"],
            "setup_operation": ["build", "reuse_previous_matrix"],
            "krylov_recycle_dimension": [0, 200],
            "rhs_per_setup": [1, max_rhs],
            "selected_verifier_accepted_commit_only": True,
            "failed_candidate_state_mutation_forbidden": True,
        }
    raise ValueError(f"unsupported workload regime: {regime}")


def _arm_role(row: dict[str, Any]) -> str:
    controller = str(row["controller"])
    feedback = row.get("feedback_arm")
    if controller == "fixed_parent_anchor":
        return "shared_anchor"
    if row["research_question"] == "RQ1":
        if controller == "structured_free_parent_sequential":
            return "primary_treatment"
        if controller == "independent_best_of_n":
            return "primary_comparator"
        if controller == "one_shot":
            return "supporting_reference"
        return "supporting_mechanism_control"
    if row["research_question"] == "RQ2_F2":
        if feedback == "structured":
            return "primary_treatment"
        if feedback == "scalar":
            return "primary_comparator"
        return "supporting_control"
    if row["research_question"] == "RQ3_M":
        if controller == "atsolver":
            return "primary_treatment"
        if controller == "frozen_expert_break_even":
            return "primary_comparator"
        if controller == "rebuild_every_rhs":
            return "accounting_check"
        if controller.startswith("rq3m_portfolio_probe__"):
            return "development_calibration"
        return "supporting_comparator"
    return "secondary_extension"


def _matched_group(row: dict[str, Any]) -> str:
    rq = str(row["research_question"])
    controller = str(row["controller"])
    if rq == "RQ1":
        return (
            "rq1_horizon_matched"
            if int(row["proposal_budget"]) > 1
            else "rq1_one_step_reference"
        )
    if rq == "RQ2_F2":
        return "rq2_shared_parent" if controller == "fixed_parent_anchor" else "rq2_child_matched"
    if rq == "RQ3_M":
        if controller in {
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
            "atsolver",
        }:
            return "rq3_m_horizon_matched"
        if controller == "rebuild_every_rhs":
            return "rq3_m_accounting"
        if controller.startswith("rq3m_portfolio_probe__"):
            return "rq3_m_development_probe"
        return "rq3_m_one_step_reference"
    return f"{rq.lower()}_declared"


__all__ = [
    "PROVIDER_BACKED_CONTROLLERS",
    "build_plan_action_registry",
    "build_plan_arm_assignments",
    "build_provider_protocol",
    "build_trusted_runtime_protocol",
    "expected_plan_arm_keys",
]

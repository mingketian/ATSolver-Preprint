"""Shared, fail-closed selection of active formal-protocol arms."""

from __future__ import annotations

from agentic_solver.formal_protocol.schemas import DEFAULT_RQ1_ARMS, FormalCampaignPlan


PRIMARY_RQ3_M_ARMS = [
    "package_default",
    "frozen_expert_break_even",
    "supervised_ranker",
    "model_based_search",
    "one_shot_lifecycle_aware",
    "atsolver",
    "rebuild_every_rhs",
]
DEFAULT_RQ3_M_ARMS = list(PRIMARY_RQ3_M_ARMS)
DEFAULT_RQ3_Q_ARMS = [
    "cold_static",
    "warm_start",
    "policy_carryover",
    "carryover_prespecified_rebuild",
    "joint_independent_best_of_n",
    "joint_structured",
]
LEGACY_COMPATIBILITY_RQ3_M_ARMS = [
    "rebuild_every_rhs",
    "library_default_reuse",
    "validated_setup_reuse",
    "lifecycle_aware",
    "joint_independent_best_of_n",
    "joint_structured",
]
LEGACY_COMPATIBILITY_RQ3_Q_ARMS = [
    "cold_static",
    "warm_start",
    "policy_carryover",
    "carryover_prespecified_rebuild",
    "joint_independent_best_of_n",
    "joint_structured",
]
LEGACY_COMPATIBILITY_RQ1_ARMS = list(DEFAULT_RQ1_ARMS)

FINAL_NATIVE_PILOT_RQ1_ARMS = [
    "package_default",
    "one_shot",
    "independent_best_of_n",
    "structured_free_parent",
    "best_of_n_seeded_atsolver",
]
FINAL_NATIVE_PILOT_RQ3_ARMS = [
    "package_default",
    "joint_one_shot",
    "joint_independent_best_of_n",
    "joint_structured",
    "joint_seeded_atsolver",
]

_LIVE_RQ1_ARMS = {
    "one_shot",
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_sequential",
    "structured_free_parent",
    "best_of_n_seeded_atsolver",
    "anchored_independent_best_of_n",
    "anchored_state_only_sequential",
    "anchored_structured",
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
_LIVE_RQ3_ARMS = {
    "lifecycle_aware",
    "joint_one_shot",
    "joint_independent_best_of_n",
    "joint_structured",
    "joint_seeded_atsolver",
    "one_shot_lifecycle_aware",
    "atsolver",
    "policy_carryover",
    "carryover_prespecified_rebuild",
}


def declared_active_arms(
    plan: FormalCampaignPlan,
    research_question: str,
) -> list[str] | None:
    """Return an explicit active-arm list, or None when the plan uses defaults."""
    mapping = plan.evaluation_panel.get("active_agent_arms")
    if mapping is None:
        return None
    if not isinstance(mapping, dict):
        raise ValueError("evaluation_panel.active_agent_arms must be a mapping")
    selected = mapping.get(research_question)
    if selected is None:
        return None
    if not isinstance(selected, list) or not selected or not all(
        isinstance(value, str) and value for value in selected
    ):
        raise ValueError(
            f"active_agent_arms[{research_question}] must be a nonempty string list"
        )
    if len(set(selected)) != len(selected):
        raise ValueError(f"active_agent_arms[{research_question}] must be unique")
    return list(selected)


def active_arms_or_default(
    plan: FormalCampaignPlan,
    research_question: str,
    *,
    default: list[str],
) -> list[str]:
    """Resolve an explicit arm list against a caller-owned historical default."""
    selected = declared_active_arms(plan, research_question)
    return list(default) if selected is None else selected


def plan_requires_live_provider(plan: FormalCampaignPlan) -> bool:
    """Return whether any assigned campaign arm makes an LLM provider call."""
    assigned = {
        question for item in plan.workloads for question in item.research_questions
    }
    if "RQ1" in assigned and set(plan.rq1_arms) & _LIVE_RQ1_ARMS:
        return True
    if "RQ3_M" in assigned:
        active_m = active_arms_or_default(
            plan,
            "RQ3_M",
            default=DEFAULT_RQ3_M_ARMS,
        )
        if set(active_m) & _LIVE_RQ3_ARMS:
            return True
    if "RQ3_Q" in assigned:
        active_q = active_arms_or_default(
            plan,
            "RQ3_Q",
            default=DEFAULT_RQ3_Q_ARMS,
        )
        if set(active_q) & _LIVE_RQ3_ARMS:
            return True
    return bool(assigned & {"RQ2_F2", "RQ4"})

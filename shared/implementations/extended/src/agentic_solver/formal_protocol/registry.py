"""Prespecified arm and publication-gate registries from the paper protocol."""

from __future__ import annotations

from agentic_solver.formal_protocol.schemas import (
    ArmSpec,
    DEFAULT_RQ1_ARMS,
    RQ1ArmId,
    SeededRepairProtocol,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_ACTION_IDS,
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
)

REQUIRED_GATE_DESCRIPTIONS: dict[str, str] = {
    "population_frozen": "S/M/Q inventories, fingerprints, provenance, licenses, generators, and splits are frozen.",
    "contract_grid_frozen": "Coverage, tolerance, method, memory, timeout, deadline, and two-budget contracts are frozen.",
    "action_registry_frozen": "Typed schema, capability registry, legality rules, translations, and action hashes are frozen.",
    "verifier_frozen": "Original-system residual, failure taxonomy, RSS, timeout, replay, and public/private projection are frozen.",
    "rq_assignments_frozen": "Arms, horizons, seeds, stopping, visibility, model settings, and accounting are frozen.",
    "f2_integrity_passed": "Fixed-parent feedback branches pass schema, payload-balance, and placebo-provenance checks.",
    "rq4_corpus_frozen": "Experience-card corpus, split audit, matched controls, ranking, and contamination checks are frozen.",
    "lifecycle_protocol_frozen": "M/Q reuse, validity, invalidation, worker lifetime, state bounds, and lifecycle ledger are frozen.",
    "analysis_plan_frozen": "Estimands, confidence intervals, randomization, multiplicity, penalties, missingness, and seeds are frozen.",
    "campaign_plan_frozen": "The executable campaign plan is hash-bound to every frozen protocol artifact.",
    "reproducibility_bundle_complete": "Artifact hashes, commands, environment, hardware, provider, replay, privacy, and licenses are complete.",
}

SEEDED_SEQUENTIAL_BUDGET_CLASS = "seeded_sequential_search"


def joint_search_budget_class(controller: str) -> str:
    """Classify a joint arm by its actual call schedule, not its name prefix."""

    classes = {
        "joint_one_shot": "joint_one_step_per_unit_reference",
        "joint_independent_best_of_n": "joint_independent_best_of_n_search",
        "joint_structured": "joint_sequential_search",
        "joint_seeded_atsolver": "joint_seeded_sequential_search",
    }
    try:
        return classes[controller]
    except KeyError as exc:
        raise ValueError(f"unknown joint search controller: {controller}") from exc


def default_formal_arms(
    *,
    model_id: str,
    seeds: list[int],
    horizon: int = 4,
    temperature: float | None = 0.0,
    rq1_arms: list[RQ1ArmId] | None = None,
    best_of_n_width: int | None = None,
    seeded_repair_protocol: SeededRepairProtocol | None = None,
    include_seeded_atsolver: bool = False,
) -> list[ArmSpec]:
    """Return the prespecified arm registry; no arm receives hidden oracle information."""
    arms: list[ArmSpec] = []
    independent_width = best_of_n_width or horizon
    seeded_protocol = seeded_repair_protocol or SeededRepairProtocol(
        initial_width=independent_width,
        frontier_width=min(2, independent_width),
        repairs_per_branch=2,
    )
    for seed in seeds:
        suffix = f"seed{seed}"
        common = {"model_id": model_id, "temperature": temperature, "seed": seed}
        rq1_rows = [
                ArmSpec(
                    arm_id=f"rq1_one_shot_{suffix}",
                    research_question="RQ1",
                    controller="one_shot",
                    horizon=1,
                    comparison_budget_class="one_step_reference",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_independent_best_of_n_{suffix}",
                    research_question="RQ1",
                    controller="independent_best_of_n",
                    horizon=independent_width,
                    stopping_rule="fixed_horizon",
                    public_budget_state="fixed_initial",
                    comparison_budget_class="horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_best_of_n_seeded_atsolver_{suffix}",
                    research_question="RQ1",
                    controller="best_of_n_seeded_atsolver",
                    horizon=seeded_protocol.proposals_per_unit,
                    feedback_arm="structured",
                    history_visibility="structured",
                    stopping_rule="fixed_horizon",
                    public_budget_state="dynamic",
                    comparison_budget_class=SEEDED_SEQUENTIAL_BUDGET_CLASS,
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_state_only_sequential_{suffix}",
                    research_question="RQ1",
                    controller="state_only_sequential",
                    horizon=horizon,
                    history_visibility="state_only",
                    stopping_rule="fixed_horizon",
                    comparison_budget_class="horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_scalar_sequential_{suffix}",
                    research_question="RQ1",
                    controller="scalar_feedback_sequential",
                    horizon=horizon,
                    feedback_arm="scalar",
                    history_visibility="scalar",
                    stopping_rule="fixed_horizon",
                    comparison_budget_class="horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_free_parent_structured_{suffix}",
                    research_question="RQ1",
                    controller="structured_free_parent_sequential",
                    horizon=horizon,
                    feedback_arm="structured",
                    parent_selection="free",
                    history_visibility="structured",
                    stopping_rule="fixed_horizon",
                    comparison_budget_class="horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_package_default_{suffix}",
                    research_question="RQ1",
                    controller="package_default",
                    horizon=1,
                    comparison_budget_class="one_step_reference",
                    seed=seed,
                ),
                ArmSpec(
                    arm_id=f"rq1_scipy_sparse_direct_default_{suffix}",
                    research_question="RQ1",
                    controller="scipy_sparse_direct_default",
                    horizon=1,
                    comparison_budget_class="one_step_reference",
                    seed=seed,
                ),
                ArmSpec(
                    arm_id=f"rq1_fixed_gmres_no_pc_{suffix}",
                    research_question="RQ1",
                    controller="fixed_gmres_no_pc",
                    horizon=1,
                    comparison_budget_class="one_step_reference",
                    seed=seed,
                ),
                ArmSpec(
                    arm_id=f"rq1_anchored_independent_best_of_n_{suffix}",
                    research_question="RQ1",
                    controller="anchored_independent_best_of_n",
                    horizon=horizon,
                    stopping_rule="estimated_amortized_cost",
                    public_budget_state="fixed_initial",
                    comparison_budget_class="anchored_horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_anchored_state_only_sequential_{suffix}",
                    research_question="RQ1",
                    controller="anchored_state_only_sequential",
                    horizon=horizon,
                    history_visibility="state_only",
                    stopping_rule="estimated_amortized_cost",
                    comparison_budget_class="anchored_horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_anchored_structured_{suffix}",
                    research_question="RQ1",
                    controller="anchored_structured",
                    horizon=horizon,
                    feedback_arm="structured",
                    parent_selection="free",
                    history_visibility="structured",
                    stopping_rule="estimated_amortized_cost",
                    comparison_budget_class="anchored_horizon_matched_search",
                    **common,
                ),
                ArmSpec(
                    arm_id=f"rq1_expert_rules_{suffix}",
                    research_question="RQ1",
                    controller="expert_rules",
                    horizon=1,
                    comparison_budget_class="one_step_reference",
                    seed=seed,
                ),
                ArmSpec(
                    arm_id=f"rq1_random_legal_search_{suffix}",
                    research_question="RQ1",
                    controller="random_legal_search",
                    horizon=horizon,
                    stopping_rule="fixed_horizon",
                    comparison_budget_class="horizon_matched_search",
                    seed=seed,
                ),
            ]
        selected_rq1 = set(rq1_arms or DEFAULT_RQ1_ARMS)
        arms.extend(
            row
            for row in rq1_rows
            if (
                "structured_free_parent"
                if row.controller == "structured_free_parent_sequential"
                else "scalar_sequential"
                if row.controller == "scalar_feedback_sequential"
                else row.controller
            )
            in selected_rq1
        )
        for feedback_arm in ("none", "scalar", "structured", "placebo_structured"):
            arms.append(
                ArmSpec(
                    arm_id=f"f2_{feedback_arm}_{suffix}",
                    research_question="RQ2_F2",
                    controller="fixed_parent_feedback_intervention",
                    horizon=2,
                    feedback_arm=feedback_arm,
                    parent_selection="fixed",
                    comparison_budget_class="fixed_parent_child",
                    **common,
                )
            )
        for controller in ("rebuild_every_rhs", "library_default_reuse", "validated_setup_reuse", "lifecycle_aware"):
            arms.append(
                ArmSpec(
                    arm_id=f"rq3m_{controller}_{suffix}",
                    research_question="RQ3_M",
                    controller=controller,
                    horizon=1,
                    comparison_budget_class="matched_lifecycle",
                    **common,
                )
            )
        for controller in ("native_setup_per_rhs", "native_full_batch"):
            arms.append(
                ArmSpec(
                    arm_id=f"rq3m_{controller}_{suffix}",
                    research_question="RQ3_M",
                    controller=controller,
                    horizon=1,
                    comparison_budget_class="matched_native_batch_lifecycle",
                    **common,
                )
            )
        for controller, controller_horizon, visibility, budget_class in (
            ("package_default", 1, "none", "one_step_configuration_reference"),
            (
                "frozen_expert_break_even",
                horizon,
                "state_only",
                "horizon_matched_frozen_portfolio",
            ),
            (
                "supervised_ranker",
                horizon,
                "state_only",
                "horizon_matched_frozen_portfolio",
            ),
            ("model_based_search", horizon, "scalar", "horizon_matched_model_search"),
            ("one_shot_lifecycle_aware", 1, "none", "one_step_configuration_reference"),
            ("atsolver", horizon, "structured", "horizon_matched_sequential_feedback"),
        ):
            provider_backed = controller in {
                "one_shot_lifecycle_aware",
                "atsolver",
            }
            arms.append(
                ArmSpec(
                    arm_id=f"rq3m_{controller}_{suffix}",
                    research_question="RQ3_M",
                    controller=controller,
                    horizon=controller_horizon,
                    history_visibility=visibility,
                    stopping_rule=(
                        "first_accepted"
                        if controller_horizon == 1
                        else "fixed_horizon"
                    ),
                    comparison_budget_class=budget_class,
                    **(common if provider_backed else {"seed": seed}),
                )
            )
        for action_id in RQ3_M_PORTFOLIO_ACTION_IDS:
            controller = f"{RQ3_M_PORTFOLIO_PROBE_PREFIX}{action_id}"
            arms.append(
                ArmSpec(
                    arm_id=f"rq3m_{controller}_{suffix}",
                    research_question="RQ3_M",
                    controller=controller,
                    horizon=1,
                    stopping_rule="fixed_horizon",
                    comparison_budget_class="development_control_calibration",
                    seed=seed,
                )
            )
        joint_m_controllers = [
            ("joint_one_shot", "none"),
            ("joint_independent_best_of_n", "none"),
            ("joint_structured", "structured"),
        ]
        if include_seeded_atsolver:
            joint_m_controllers.append(("joint_seeded_atsolver", "structured"))
        for controller, visibility in joint_m_controllers:
            controller_horizon = (
                seeded_protocol.proposals_per_unit
                if controller == "joint_seeded_atsolver"
                else independent_width
                if controller == "joint_independent_best_of_n"
                else 1
                if controller == "joint_one_shot"
                else horizon
            )
            arms.append(
                ArmSpec(
                    arm_id=f"rq3m_{controller}_{suffix}",
                    research_question="RQ3_M",
                    controller=controller,
                    horizon=controller_horizon,
                    history_visibility=visibility,
                    stopping_rule="fixed_horizon",
                    public_budget_state=(
                        "fixed_initial" if controller == "joint_independent_best_of_n" else "dynamic"
                    ),
                    comparison_budget_class=joint_search_budget_class(controller),
                    **common,
                )
            )
        for controller in (
            "cold_static",
            "warm_start",
            "policy_carryover",
            "carryover_prespecified_rebuild",
            "cross_matrix_setup_reuse",
            "setup_reuse_krylov_recycling",
        ):
            arms.append(
                ArmSpec(
                    arm_id=f"rq3q_{controller}_{suffix}",
                    research_question="RQ3_Q",
                    controller=controller,
                    horizon=1,
                    comparison_budget_class="matched_sequence_lifecycle",
                    **common,
                )
            )
        arms.append(
            ArmSpec(
                arm_id=f"rq3q_package_default_{suffix}",
                research_question="RQ3_Q",
                controller="package_default",
                horizon=1,
                stopping_rule="fixed_horizon",
                comparison_budget_class="one_step_per_unit_reference",
                seed=seed,
            )
        )
        joint_q_controllers = [
            ("joint_one_shot", "none"),
            ("joint_independent_best_of_n", "none"),
            ("joint_structured", "structured"),
        ]
        if include_seeded_atsolver:
            joint_q_controllers.append(("joint_seeded_atsolver", "structured"))
        for controller, visibility in joint_q_controllers:
            controller_horizon = (
                seeded_protocol.proposals_per_unit
                if controller == "joint_seeded_atsolver"
                else independent_width
                if controller == "joint_independent_best_of_n"
                else 1
                if controller == "joint_one_shot"
                else horizon
            )
            arms.append(
                ArmSpec(
                    arm_id=f"rq3q_{controller}_{suffix}",
                    research_question="RQ3_Q",
                    controller=controller,
                    horizon=controller_horizon,
                    history_visibility=visibility,
                    stopping_rule="fixed_horizon",
                    public_budget_state=(
                        "fixed_initial" if controller == "joint_independent_best_of_n" else "dynamic"
                    ),
                    comparison_budget_class=joint_search_budget_class(controller),
                    **common,
                )
            )
        for retrieval in ("off", "random_irrelevant", "compatible"):
            arms.append(
                ArmSpec(
                    arm_id=f"rq4_{retrieval}_{suffix}",
                    research_question="RQ4",
                    controller="retrieval_conditioned_policy",
                    horizon=horizon,
                    retrieval_condition=retrieval,
                    history_visibility="structured",
                    comparison_budget_class="matched_retrieval",
                    **common,
                )
            )
    return arms

#!/usr/bin/env python3
"""Rebuild RQ1, RQ2 and RQ3-M on the advisor's population.

The three inherited claims were selected out of the 628-workload panel by
contract shape — RQ1 took the S contracts declaring exactly 4/4 — and that rule
cannot pick anything out of a population whose rows all declare 6/6. Left alone
they would keep running on the panel this study replaced, which is the panel
where one workload in fifty separated any two arms.

What changes is the population and nothing else. Each plan keeps its own arms,
its own contrast, its own evidence tier and its own pooling rule, because those
are what the claims mean.

RQ3-M is a claim here at the owner's direction. The advisor's document calls
multi-RHS reuse an optional extension; that is a framing decision for the
write-up and does not change what is measured, so the experiment runs in full.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.feedback import (
    SCALAR_ALLOWLIST,
    STRUCTURED_ALLOWLIST,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_protocol import (
    native_fixed_default_action,
    native_rq2_fixed_parent_action,
)
from agentic_solver.formal_protocol.sequential_policy import (
    default_sequential_protocol,
)
from agentic_solver.formal_protocol.schemas import FormalActionProposal
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
    native_rq3_m_portfolio,
)

RQ1_ARMS = [
    "one_shot",
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_sequential",
    "structured_free_parent",
]
RQ2_INTERVENTIONS = ["none", "scalar", "structured", "placebo_structured"]
RQ3_Q_ALL_CHANGED_SHIFTS = [0.0, 1.0e-5, 1.0e-4, 1.0e-3]
RQ3_Q_MIXED_SHIFTS = [0.0, 0.0, 1.0e-3, 1.0e-3]

# These fields identify the superseded 628-descriptor population rather than
# the experimental method being migrated.  Keeping them in an advisor plan
# makes a new 35-case run look as though it still belongs to the old panel.
_LEGACY_POPULATION_METADATA_KEYS = {
    "benchmark_dataset_construction_protocol_sha256",
    "benchmark_dataset_path",
    "benchmark_dataset_sha256",
    "canonical_contract_workload_ids",
    "canonical_descriptor_count",
    "contract_sensitivity_workload_ids",
    "deduplicate_complete_descriptors",
    "preserve_source_contracts_outside_canonical_ids",
    "source_collections_are_provenance_aliases_only",
    "source_label_count",
}


def _research_evidence_fields(base) -> dict[str, str]:
    """Carry the advisor population's real selection/evidence status forward."""

    keys = (
        "benchmark_evidence_tier",
        "source_population_evidence_tier",
        "intended_execution_evidence_tier",
        "population_selection_mode",
        "claim_eligibility",
    )
    missing = [key for key in keys if not base.evaluation_panel.get(key)]
    if missing:
        raise ValueError(f"advisor base plan lacks evidence fields: {missing}")
    return {key: str(base.evaluation_panel[key]) for key in keys}


def _advisor_panel_from_source(base, source) -> dict[str, object]:
    """Keep an inherited method design without inheriting its old population.

    The source plans remain the authority for arm semantics and causal
    contrasts.  Population identity, provider settings, budgets, implementation
    identity and native bindings come from the advisor base plan.  The source
    plan is named explicitly for provenance instead of leaking hundreds of old
    workload IDs into a new executable plan.
    """

    panel = dict(source.evaluation_panel)
    for key in _LEGACY_POPULATION_METADATA_KEYS:
        panel.pop(key, None)
    panel.update(dict(base.evaluation_panel))
    panel.update(
        {
            "inherited_method_source_plan_id": source.plan_id,
            "inherited_method_source_plan_sha256": source.plan_sha256,
        }
    )
    return panel


def _reidentified_contract(contract, **updates):
    """Apply contract changes and bind a fresh ID to the changed payload."""

    provisional = contract.model_copy(
        update={**updates, "contract_id": "pending-derived-contract"}
    )
    identity = json.loads(
        provisional.model_copy(update={"contract_id": ""}).model_dump_json()
    )
    return provisional.model_copy(
        update={"contract_id": f"native-contract::{canonical_sha256(identity)}"}
    )


def _advisor_rhs_batch_seeds(workload, rhs_count: int) -> list[int]:
    """Keep the declared S RHS as member zero without duplicating its seed.

    ``rhs_for_seed(..., 0)`` means "reuse the case's loaded RHS".  Advisor
    cases load their declared seeded-Gaussian S RHS first (seed 7), so the
    naive ladder ``range(rhs_count)`` repeats that vector when it later reaches
    seed 7.  The sentinel zero anchors every batch to the S workload; positive
    generated seeds therefore skip the already materialized source seed.
    """

    if rhs_count < 1:
        raise ValueError("an RHS batch must contain at least one member")
    source = workload.case_specs[0].params
    if source.get("rhs_protocol") != "seeded_gaussian":
        raise ValueError("advisor RHS batches require a seeded-Gaussian source")
    declared_seed = int(source["rhs_seed"])
    seeds = [0]
    candidate = 1
    while len(seeds) < rhs_count:
        if candidate != declared_seed:
            seeds.append(candidate)
        candidate += 1
    return seeds


def _rq1(base, source, implementation_sha256: str):
    """The five-rung ladder, unchanged except for the workloads under it."""

    panel = {
        **_advisor_panel_from_source(base, source),
        **_research_evidence_fields(base),
        # Keeping the source protocol name is what keeps this claim's
        # preflight design guard switched on; see _rq3m.
        "comparison_protocol": source.evaluation_panel["comparison_protocol"],
        "comparison_system_id": "rq1_matched_feedback",
        "evidence_tier": "confirmatory_mechanism",
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "population_id": "advisor-research-v1",
        "classification": ["S"],
        "candidate_budget_per_arm": base.horizon,
        "selection_rule": (
            "complete_advisor_research_v1_population_no_outcome_filter_v1"
        ),
        "prespecified_panel_identity_sha256": canonical_sha256(
            sorted(item.workload.workload_id for item in base.workloads)
        ),
        # The advisor's study config leaves per_action_timeout_sec unset and
        # its _contract overwrites the 30.0 every population row declares.
        # The bound is kept because the population's difficulty classes are
        # defined at it -- "direct only" means no HYPRE action converged
        # within 30 s -- so an unbounded action would accept solves those
        # labels say do not exist, and the labels are why this panel can
        # separate arms at all.
        "per_action_timeout_source": "population_declared_30s_matching_the_frozen_probe",
        "primary_contrast": "structured_free_parent_vs_independent_best_of_n",
        "supporting_reference_arms": ["one_shot"],
        "supporting_feedback_arms": ["state_only_sequential", "scalar_sequential"],
        "ladder_rationale": (
            "each rung adds one kind of information: state_only - independent "
            "is memory of which actions were already tried, scalar - state_only "
            "is whether they worked and by how much (the five headline "
            "measurements), and structured - scalar is the full execution "
            "record together with a deterministic diagnosis of the failure. "
            "The last rung is compound by construction rather than by "
            "oversight: structured feedback is what ATSolver actually runs on, "
            "and narrowing it to the diagnosis alone would measure a policy "
            "the paper does not propose. Separating the diagnosis from the "
            "length of the record it arrives in is RQ2's placebo, not RQ1's"
        ),
        "rung_payload_sizes": {
            "state_only_sequential": 0,
            "scalar_sequential": len(SCALAR_ALLOWLIST),
            "structured_free_parent": len(STRUCTURED_ALLOWLIST),
        },
        "result_pooling_rule": "never_pool_rq1_with_the_contribution_channels",
        # RQ1's comparators are the five rungs in rq1_arms, so there is no
        # separate lifecycle arm set.
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "advisor-rq1-matched-feedback",
                "protocol_sha256": implementation_sha256,
                "rq1_arms": RQ1_ARMS,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq1_matched_feedback_advisor_v1",
            }
        )
    )


def _rq2(base, source, implementation_sha256: str):
    """The fixed-parent intervention, which is what attributes RQ1's effect."""

    workloads = [
        item.model_copy(
            update={
                "research_questions": ["RQ2_F2"],
                "fixed_action": native_rq2_fixed_parent_action(
                    item.workload.contract
                ),
                "placebo_public_result": None,
                "placebo_source_provenance_sha256": None,
            }
        )
        for item in base.workloads
    ]
    workload_identity = canonical_sha256(
        sorted(item.workload.workload_id for item in workloads)
    )
    provenance_groups = {
        value
        for item in workloads
        for value in item.workload.provenance_sha256s
    }

    panel = {
        **_advisor_panel_from_source(base, source),
        **_research_evidence_fields(base),
        # Keeping the source protocol name is what keeps this claim's
        # preflight design guard switched on; see _rq3m.
        "comparison_protocol": source.evaluation_panel["comparison_protocol"],
        "comparison_system_id": "rq2_fixed_parent",
        "evidence_tier": "confirmatory_mechanism_after_placebo_binding",
        "execution_readiness": "blocked_until_real_disjoint_placebo_bank_is_attached",
        "population_id": "advisor-research-v1",
        "classification": ["S"],
        "prespecified_panel_identity_sha256": workload_identity,
        "intervention_arms": RQ2_INTERVENTIONS,
        "eligibility_rule": "prespecified_parent_failure",
        "candidate_parent_count": len(workloads),
        "candidate_parent_provenance_group_count": len(provenance_groups),
        "candidate_parent_population": (
            "complete_advisor_research_v1_population_before_parent_outcomes"
        ),
        "fixed_parent_protocol": "native_gmres_none_max_iter_2_v1",
        "fixed_parent_selection": (
            "all_advisor_research_v1_single_rhs_contracts_before_parent_outcomes"
        ),
        "fixed_parent_artifact_protocol": (
            "execute_once_then_hash_bind_and_freeze_before_any_child_call_v1"
        ),
        "parent_terminal_exclusion_rule": "trusted_stop_recommended_true_v1",
        "primary_effect_measure": "paired_risk_difference",
        "no_hidden_rescue": True,
        "primary_contrast": "structured_feedback_vs_scalar_feedback",
        "held_fixed": [
            "workload",
            "parent action",
            "trusted parent outcome",
            "legal action domain",
            "remaining budgets",
        ],
        "placebo_rule": (
            "schema-, presentation- and token-matched, permuted from a different "
            "parent within a prespecified matching stratum; if the placebo works "
            "as well, the benefit was context length rather than information"
        ),
        "primary_endpoint": "parent-paired difference in next-proposal trusted acceptance",
        # The source plan named the projections intervention_arms and listed
        # exactly which scalar fields the scalar arm may see. Both are carried
        # forward: the arm names moved into rq1_arms, but dropping the field
        # list would leave "scalar projection" undefined, and dropping the bank
        # dependency would hide which upstream job has to run first.
        "scalar_feedback_fields": list(
            source.evaluation_panel.get("scalar_feedback_fields") or []
        ),
        "feedback_bank_dependency": source.evaluation_panel.get(
            "feedback_bank_dependency"
        ),
        "result_pooling_rule": "never_pool_rq2_with_free_running_rq1_trajectories",
        # RQ2's comparators are the four projections in rq1_arms.
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "advisor-rq2-fixed-parent",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                # RQ2 runs its four projections inside the fixed-parent
                # controller. rq1_arms is not the intervention registry.
                "rq1_arms": list(source.rq1_arms),
                "evaluation_panel": panel,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": "prespecified_parent_failure",
                "sequential_atsolver_protocol": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq2_fixed_parent_advisor_v1",
            }
        )
    )


def _frozen_expert_action(source, rhs_count: int) -> FormalActionProposal:
    """The frozen expert's setup choice for a batch of ``rhs_count`` systems.

    In the source plan this action is a pure function of the batch size, and the
    only field that moves with it is ``lifecycle.rhs_per_setup``: one setup is
    built and reused across the whole batch. That is the amortization baseline
    ATSolver is measured against, so a batch size the source never probed is
    still well defined — take the action and declare the batch it covers.
    """

    by_count: dict[int, dict] = {}
    template: dict | None = None
    for item in source.workloads:
        action = item.fixed_action
        if action is None:
            continue
        payload = json.loads(action.model_dump_json()) if hasattr(action, "model_dump_json") else dict(action)
        by_count.setdefault(item.workload.contract.rhs_count, payload)
        template = template or payload
    if template is None:
        raise SystemExit(
            "the RQ3-M source plan declares no fixed_action; without the frozen "
            "expert's setup choice primary_contrast has nothing on its other side"
        )
    exact = by_count.get(rhs_count)
    if exact is not None:
        return FormalActionProposal.model_validate(exact)
    projected = json.loads(json.dumps(template))
    # lifecycle is a sibling of action, not a field inside it.
    lifecycle = projected.get("lifecycle")
    if not isinstance(lifecycle, dict) or "rhs_per_setup" not in lifecycle:
        raise SystemExit(
            "the frozen expert's action carries no lifecycle.rhs_per_setup, so a "
            f"batch of {rhs_count} cannot be projected from the probed sizes "
            f"{sorted(by_count)}"
        )
    lifecycle["rhs_per_setup"] = rhs_count
    return FormalActionProposal.model_validate(projected)


def _rq3m(base, source, implementation_sha256: str, rhs_counts: list[int],
          case_ids: list[str]):
    """Setup amortization over a declared RHS batch.

    The population declares one right-hand side per row, so the batch sizes have
    to be materialized here rather than read off the manifest. Carrying them in
    the evaluation panel alone would leave the plan executing single-RHS runs
    while claiming to have swept a batch ladder: there is nothing to amortize a
    setup over when every workload solves once, and the break-even point the
    contrast names would be estimated from a single abscissa.

    Every advisor-selected research operator is crossed with the ladder. The
    ladder starts at 2 rather than at the advisor's 1 because the schema
    ties the question to the regime — ``FormalWorkloadPlan`` refuses to label a
    regime-S workload ``RQ3_M`` — and a batch of one is regime S. It is the
    right refusal: a setup used for one solve has amortized over nothing, and
    that point is what the single-RHS suites already measure. Two is the
    smallest batch on which the question means anything, and {2, 8, 32} still
    spans sixteenfold, which is what locating a break-even needs.

    The arms stay the seven prespecified lifecycle policies rather than the
    advisor's four numeric probes, because RQ3-M is a claim here.
    """

    illegal = sorted({count for count in rhs_counts if count < 2})
    if illegal:
        raise SystemExit(
            f"RQ3-M batch sizes must be at least 2; got {illegal}. A batch of one "
            "is regime S, and FormalWorkloadPlan refuses to label a regime-S "
            "workload RQ3_M."
        )
    ladder = sorted(set(rhs_counts))
    if len(ladder) < 2:
        raise SystemExit(
            f"RQ3-M needs at least two batch sizes to locate a break-even point; "
            f"got {ladder}"
        )
    selected = [
        item
        for item in base.workloads
        if item.workload.case_specs[0].case_id in set(case_ids)
    ]
    missing = sorted(set(case_ids) - {i.workload.case_specs[0].case_id for i in selected})
    if missing:
        raise SystemExit(
            f"RQ3-M names cases the population does not contain: {missing}"
        )

    expanded = []
    for item in selected:
        for count in ladder:
            contract = _reidentified_contract(
                item.workload.contract,
                regime="M",
                rhs_count=count,
                # The declared contract weights its single member at 1.0,
                # i.e. uniform coverage. Widening the batch has to widen the
                # weights with it or the contract no longer describes the
                # systems it governs.
                coverage_weights=(
                    None
                    if item.workload.contract.coverage_weights is None
                    else [1.0] * count
                ),
            )
            workload = item.workload.model_copy(
                update={
                    "workload_id": f"{item.workload.workload_id}::rhs{count}",
                    "contract": contract,
                    "rhs_seeds": _advisor_rhs_batch_seeds(item.workload, count),
                    "rhs_paths": [],
                    "rhs_provenance_sha256s": [],
                }
            )
            expanded.append(
                item.model_copy(
                    update={
                        "workload": workload,
                        "research_questions": ["RQ3_M"],
                        "fixed_action": _frozen_expert_action(source, count),
                    }
                )
            )

    panel = {
        **_advisor_panel_from_source(base, source),
        **_research_evidence_fields(base),
        # This version name activates the full-population C5-M guard. It must
        # not fall back to the historical four-operator protocol.
        "comparison_protocol": "rq3_m_native_amortization_v4",
        "population_id": "advisor-research-v1",
        "classification": ["M"],
        "active_agent_arms": dict(
            source.evaluation_panel.get("active_agent_arms") or {}
        ),
        "base_problem_count": len(selected),
        "rhs_counts": ladder,
        "rhs_count_grid": ladder,
        "candidate_budget_for_search_arms": base.horizon,
        "advisor_population_amortization_protocol": (
            "all_35_advisor_research_operators_crossed_with_rhs_2_8_32_v1"
        ),
        "population_scope": "all_35_advisor_research_workloads",
        "population_workload_count": 35,
        "prespecified_panel_identity_sha256": canonical_sha256(
            sorted(item.workload.workload_id for item in selected)
        ),
        "advisor_rhs_seed_protocol": (
            "seed0_reuses_declared_s_rhs_then_positive_seeds_excluding_declared_seed_v1"
        ),
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "advisor-rq3m-setup-amortization",
                "protocol_sha256": implementation_sha256,
                "workloads": expanded,
                # RQ3-M's comparators are the seven lifecycle policies in
                # active_agent_arms, not the RQ1 ladder the base plan carries.
                # Leaving the base's rq1_arms here would put five feedback rungs
                # into an amortization plan that has no use for them.
                "rq1_arms": list(source.rq1_arms or []),
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3m_setup_amortization_advisor_v2",
            }
        )
    )


def _q_contract(source, *, sequence_length: int, plan_horizon: int):
    """Re-contract one advisor S case as a prespecified Q sequence."""

    provisional = source.model_copy(
        update={
            "contract_id": "pending",
            "regime": "Q",
            "system_count": sequence_length,
            "rhs_count": 1,
            "coverage_weights": [1.0] * sequence_length,
            "proposal_budget": sequence_length + plan_horizon,
            "trusted_execution_budget": sequence_length + plan_horizon,
        }
    )
    identity = provisional.model_copy(update={"contract_id": ""})
    return provisional.model_copy(
        update={"contract_id": f"native-contract::{canonical_sha256(identity)}"}
    )


def _q_workloads(base, *, shifts: list[float], mode: str):
    """Derive outcome-blind same-dimension sequences from advisor matrices."""

    selected = {
        item.workload.workload_id: item
        for item in base.workloads
    }
    if len(selected) != 35:
        raise SystemExit(
            "RQ3-Q requires the complete 35-workload advisor research population"
        )
    workloads = []
    for source_id in sorted(selected):
        item = selected[source_id]
        source_spec = item.workload.case_specs[0]
        source_provenance = item.workload.provenance_sha256s[0]
        specs = []
        for position, shift in enumerate(shifts):
            metadata = dict(source_spec.params.get("metadata") or {})
            metadata.update(
                {
                    "matrix_origin": (
                        f"advisor_research_v1_q_{mode}_diagonal_shift_variant"
                    ),
                }
            )
            specs.append(
                source_spec.model_copy(
                    update={
                        "case_id": f"{source_id}::q-{mode}::system={position}",
                        "params": {
                            **dict(source_spec.params),
                            "operator_diagonal_shift_relative": shift,
                            "q_source_workload_id": source_id,
                            "q_sequence_position": position,
                            "metadata": metadata,
                        },
                    }
                )
            )
        contract = _q_contract(
            item.workload.contract,
            sequence_length=len(specs),
            plan_horizon=base.horizon,
        )
        workload = item.workload.model_copy(
            update={
                "workload_id": f"advisor-q-{mode}::{source_id}",
                "contract": contract,
                "case_specs": specs,
                "rhs_seeds": [7] * len(specs),
                "rhs_paths": [],
                "provenance_sha256s": [source_provenance] * len(specs),
                "rhs_provenance_sha256s": [],
            }
        )
        workloads.append(
            item.model_copy(
                update={
                    "workload": workload,
                    "research_questions": ["RQ3_Q"],
                    "fixed_action": native_fixed_default_action(contract),
                    "q_rebuild_rule": "rebuild_each_system",
                }
            )
        )
    return workloads


def _rq3q(base, source, implementation_sha256: str, *, mode: str):
    """Build the full-population C5 sequence protocol on advisor matrices."""

    if mode == "all_changed":
        shifts = RQ3_Q_ALL_CHANGED_SHIFTS
        plan_id = "advisor-rq3q-native-lifecycle"
        analysis_revision = "rq3_q_native_lifecycle_advisor_v2"
        excluded_key = "excluded_mixed_transition_workload_count"
    elif mode == "mixed":
        shifts = RQ3_Q_MIXED_SHIFTS
        plan_id = "advisor-rq3q-policy-transition"
        analysis_revision = "rq3_q_policy_transition_advisor_v2"
        excluded_key = "excluded_all_changed_workload_count"
    else:  # pragma: no cover - private builder invariant.
        raise ValueError(f"unknown Q transition mode: {mode}")

    workloads = _q_workloads(base, shifts=shifts, mode=mode)
    panel = {
        **_advisor_panel_from_source(base, source),
        **_research_evidence_fields(base),
        # The version names activate the full-population C5-Q guards.
        "comparison_protocol": (
            "rq3_q_native_lifecycle_v3"
            if mode == "all_changed"
            else "rq3_q_policy_transition_v2"
        ),
        "population_id": "advisor-research-v1",
        "classification": ["Q"],
        "active_agent_arms": dict(
            source.evaluation_panel.get("active_agent_arms") or {}
        ),
        "advisor_population_sequence_protocol": (
            "checksum_verified_source_matrix_relative_diagonal_shift_v1"
        ),
        "advisor_q_source_case_ids": sorted(
            str(item.workload.case_specs[0].params["q_source_workload_id"])
            for item in workloads
        ),
        "advisor_q_shift_grid": shifts,
        "source_q_workload_count": len(workloads),
        "eligible_q_workload_count": len(workloads),
        "excluded_identical_operator_workload_count": 0,
        excluded_key: 0,
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "confirmatory_c5_complex_workload_lifecycle",
        "primary_claim_eligible": True,
        "contribution": "C5",
        "population_scope": "all_35_advisor_research_workloads",
        "population_workload_count": 35,
        "prespecified_panel_identity_sha256": canonical_sha256(
            sorted(
                str(item.workload.case_specs[0].params["q_source_workload_id"])
                for item in workloads
            )
        ),
        "primary_contrast": "joint_structured_vs_carryover_prespecified_rebuild",
        "result_pooling_rule": "never_pool_q_transition_modes_with_each_other",
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": plan_id,
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["package_default"],
                "sequential_atsolver_protocol": (
                    source.sequential_atsolver_protocol
                    or default_sequential_protocol()
                ),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": analysis_revision,
            }
        )
    )


def _rq2_feedback_source(development, implementation_sha256: str):
    """Use the advisor's seven development cases for the real placebo bank."""

    workloads = [
        item.model_copy(
            update={
                "research_questions": ["RQ1"],
                "fixed_action": None,
                "placebo_public_result": None,
                "placebo_source_provenance_sha256": None,
                "q_rebuild_rule": None,
            }
        )
        for item in development.workloads
    ]
    panel = {
        **dict(development.evaluation_panel),
        "artifact_role": "rq2_development_feedback_source",
        "source_split": "development",
        "comparison_protocol": "rq2_feedback_source_v1",
        "comparison_system_id": "advisor_rq2_feedback_source",
        "source_population_sha256": development.evaluation_panel.get(
            "population_candidate_sha256"
        ),
        "source_workload_count": len(workloads),
        "source_family_group_count": len(
            {
                value
                for item in workloads
                for value in item.workload.provenance_sha256s
            }
        ),
        "retrieval_card_promotion_allowed": False,
        "efficacy_evidence_allowed": False,
        "evidence_tier": "development",
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "result_pooling_rule": "feedback_bank_source_only_never_efficacy",
    }
    return bind_campaign_plan(
        development.model_copy(
            update={
                "plan_id": "advisor-rq2-development-feedback-source",
                "purpose": "development_pilot",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "retrieval_corpus_path": None,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq2_feedback_source_advisor_v1",
            }
        )
    )


def _development_m_contract(source, rhs_count: int):
    provisional = source.model_copy(
        update={
            "contract_id": "pending",
            "regime": "M",
            "system_count": 1,
            "rhs_count": rhs_count,
            "coverage_weights": (
                None
                if source.coverage_weights is None
                else [1.0] * rhs_count
            ),
            "proposal_budget": 1,
            "trusted_execution_budget": 1,
            "allow_direct": True,
            "search_stopping_rule": "fixed_horizon",
        }
    )
    identity = provisional.model_copy(update={"contract_id": ""})
    return provisional.model_copy(
        update={"contract_id": f"native-contract::{canonical_sha256(identity)}"}
    )


def _rq3m_control_source(development, implementation_sha256: str):
    """Cross the advisor development cases with the frozen RHS probe grid."""

    rhs_grid = [2, 4, 8, 16, 32]
    workloads = []
    for item in development.workloads:
        for rhs_count in rhs_grid:
            contract = _development_m_contract(
                item.workload.contract, rhs_count
            )
            workload = item.workload.model_copy(
                update={
                    "workload_id": (
                        f"rq3m-development::{item.workload.workload_id}::rhs{rhs_count}"
                    ),
                    "contract": contract,
                    "rhs_seeds": _advisor_rhs_batch_seeds(
                        item.workload, rhs_count
                    ),
                    "rhs_paths": [],
                    "rhs_provenance_sha256s": [],
                }
            )
            workloads.append(
                item.model_copy(
                    update={
                        "workload": workload,
                        "research_questions": ["RQ3_M"],
                        "fixed_action": native_fixed_default_action(contract),
                        "q_rebuild_rule": None,
                    }
                )
            )
    action_ids = [entry.action_id for entry in native_rq3_m_portfolio()]
    panel = {
        **dict(development.evaluation_panel),
        "comparison_protocol": "rq3_m_development_portfolio_probe_v1",
        "comparison_system_id": "advisor_rq3_m_development_source",
        "comparison_system_class": "development_control_calibration",
        "execution_readiness": "development_only_never_efficacy",
        "evidence_tier": "development",
        "active_agent_arms": {
            "RQ3_M": [
                f"{RQ3_M_PORTFOLIO_PROBE_PREFIX}{action_id}"
                for action_id in action_ids
            ]
        },
        "provider_calls_expected": 0,
        "rhs_count_grid": rhs_grid,
        "advisor_rhs_seed_protocol": (
            "seed0_reuses_declared_s_rhs_then_positive_seeds_excluding_declared_seed_v1"
        ),
        "portfolio_action_ids": action_ids,
        "advisor_development_source_case_count": len(development.workloads),
        "advisor_development_source_family_count": len(
            {
                value
                for item in development.workloads
                for value in item.workload.provenance_sha256s
            }
        ),
        "formal_outcome_updates_forbidden": True,
        "result_pooling_rule": "development_only_by_family_action_and_rhs_count",
    }
    return bind_campaign_plan(
        development.model_copy(
            update={
                "plan_id": "advisor-rq3-m-development-source",
                "purpose": "development_pilot",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "horizon": 1,
                "best_of_n_width": 1,
                "rq1_arms": ["package_default"],
                "sequential_atsolver_protocol": None,
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq3_m_development_portfolio_probe_advisor_v1",
            }
        )
    )


def _rq1_budget(primary, budget: int, grid: list[int], default: int):
    """The matched-budget axis: horizon and Best-of-N move together.

    This is the one sweep that keeps the RQ1 comparison matched while changing
    how much of it there is, so it answers whether the ladder's ordering is a
    property of the policies or of the particular budget they were given. The
    repair-slack axis asks the complementary question by moving the horizon
    with N held at the default, which is why both exist.
    """

    workloads = []
    for item in primary.workloads:
        source = item.workload.contract
        contract = source.model_copy(
            update={
                "contract_id": f"{source.contract_id}::rq1-budget-b{budget}",
                "proposal_budget": budget,
                "trusted_execution_budget": budget,
                "search_stopping_rule": "fixed_horizon",
            }
        )
        workloads.append(
            item.model_copy(
                update={
                    "workload": item.workload.model_copy(update={"contract": contract})
                }
            )
        )
    panel = {
        **dict(primary.evaluation_panel),
        "comparison_protocol": "rq1_budget_sensitivity_v1",
        "comparison_system_id": f"rq1_budget_sensitivity_b{budget}",
        "comparison_system_class": "prespecified_budget_sensitivity",
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "evidence_tier": "prespecified_diagnostic_budget_sensitivity",
        "candidate_budget_per_arm": budget,
        "selection_rule": "same_primary_rq1_workloads_recontracted_by_budget_only_v1",
        "primary_claim_eligible": False,
        "sensitivity_axis": "matched_search_budget",
        "sensitivity_value": budget,
        "sensitivity_grid": grid,
        "confirmatory_default": default,
        "supporting_reference_arms": [],
        "supporting_feedback_arms": [],
        "result_pooling_rule": "never_pool_budget_sensitivity_with_primary_rq1",
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        primary.model_copy(
            update={
                "plan_id": f"advisor-rq1-budget-sensitivity-b{budget}",
                "workloads": workloads,
                "horizon": budget,
                "best_of_n_width": budget,
                "rq1_arms": ["independent_best_of_n", "structured_free_parent"],
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "rq1_budget_sensitivity_advisor_v1",
            }
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--development-base-plan", type=Path, required=True)
    parser.add_argument("--rq1-source", type=Path, required=True)
    parser.add_argument("--rq2-source", type=Path, required=True)
    parser.add_argument("--rq3m-source", type=Path, required=True)
    parser.add_argument("--rq3q-lifecycle-source", type=Path, required=True)
    parser.add_argument("--rq3q-policy-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--implementation-sha256", required=True)
    parser.add_argument(
        "--budget-grid",
        default="2,3,6",
        help=(
            "matched-budget sensitivity points. Two is the smallest budget on "
            "which sequential feedback exists at all; six is the budget the "
            "population declares, which makes the upper point a stated "
            "operating condition rather than an arbitrary doubling"
        ),
    )
    parser.add_argument("--rhs-counts", default="2,8,32")
    parser.add_argument(
        "--rq3m-cases",
        default=None,
        help="optional comma-separated research workload IDs; omitted means all 35",
    )
    args = parser.parse_args(argv)

    base = load_campaign_plan(args.base_plan, require_frozen=False)
    development = load_campaign_plan(
        args.development_base_plan, require_frozen=False
    )
    rhs_counts = [int(v) for v in args.rhs_counts.split(",")]
    rq3m_cases = (
        [v.strip() for v in args.rq3m_cases.split(",") if v.strip()]
        if args.rq3m_cases
        else [item.workload.case_specs[0].case_id for item in base.workloads]
    )

    budget_grid = sorted({int(v) for v in args.budget_grid.split(",")})
    if base.horizon not in budget_grid:
        raise SystemExit(
            f"the budget grid {budget_grid} does not contain the confirmatory "
            f"default {base.horizon}; a sensitivity axis that does not bracket "
            "its own default cannot say which side a result moved toward"
        )

    rq1 = _rq1(
        base,
        load_campaign_plan(args.rq1_source, require_frozen=False),
        args.implementation_sha256,
    )
    built = {
        "mechanism_rq1_matched_feedback": _rq1(
            base, load_campaign_plan(args.rq1_source, require_frozen=False),
            args.implementation_sha256,
        ),
        "mechanism_rq2_fixed_parent": _rq2(
            base, load_campaign_plan(args.rq2_source, require_frozen=False),
            args.implementation_sha256,
        ),
        "mechanism_rq3_m_amortization": _rq3m(
            base, load_campaign_plan(args.rq3m_source, require_frozen=False),
            args.implementation_sha256, rhs_counts, rq3m_cases,
        ),
        "mechanism_rq3_q_lifecycle": _rq3q(
            base,
            load_campaign_plan(args.rq3q_lifecycle_source, require_frozen=False),
            args.implementation_sha256,
            mode="all_changed",
        ),
        "mechanism_rq3_q_policy_transition": _rq3q(
            base,
            load_campaign_plan(args.rq3q_policy_source, require_frozen=False),
            args.implementation_sha256,
            mode="mixed",
        ),
        "rq2_feedback_bank_source": _rq2_feedback_source(
            development, args.implementation_sha256
        ),
        "rq3_m_control_calibration": _rq3m_control_source(
            development, args.implementation_sha256
        ),
        **{
            f"sensitivity_rq1_budget_{budget}": _rq1_budget(
                rq1, budget, budget_grid, base.horizon
            )
            for budget in budget_grid
            if budget != base.horizon
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for job_id, plan in built.items():
        path = args.output_dir / f"{job_id}.candidate.json"
        atomic_write_json(path, json.loads(plan.model_dump_json()))
        index[job_id] = {
            "path": str(path),
            "plan_sha256": plan.plan_sha256,
            "workloads": len(plan.workloads),
            "arms": list(plan.rq1_arms or []),
        }
    print(json.dumps({"generated": index}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

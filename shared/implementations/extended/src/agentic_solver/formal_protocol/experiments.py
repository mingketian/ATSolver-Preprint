"""Matched RQ1 and fixed-parent F2 formal experiment runners."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentic_solver.formal_protocol.controls import (
    AnchoredCostAwareProposer,
    ExpertRuleProposer,
    FixedGmresNoPreconditionerProposer,
    NativeFixedExpertPortfolioProposer,
    PackageDefaultProposer,
    RandomLegalProposer,
    SciPySparseDirectDefaultProposer,
)
from agentic_solver.formal_protocol.feedback import (
    action_branch_changed,
    build_feedback_payload,
    diagnosis_relevant_action_change,
    validate_feedback_balance,
)
from agentic_solver.formal_protocol.manifest import (
    canonical_sha256,
    formal_proposal_sha256,
)
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.formal_protocol.placebo_bank import (
    FrozenPlaceboBank,
    select_matched_placebo_record,
)
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    select_frozen_experience_with_audit,
)
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.proposer import FormalProposer, ScriptedFormalProposer, parse_formal_proposal
from agentic_solver.formal_protocol.registry import (
    SEEDED_SEQUENTIAL_BUDGET_CLASS,
    joint_search_budget_class,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    NativeRQ3MPortfolioProposer,
)
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol
from agentic_solver.formal_protocol.schemas import (
    DEFAULT_RQ1_ARMS,
    FormalArmSummary,
    FormalCampaignResult,
    FixedParentArtifact,
    FormalLifecycleIntent,
    FormalWorkload,
    FrozenExperienceCorpus,
    HistoryVisibility,
    IsolatedFormalWorkloadResult,
    RQ2CampaignAnalysis,
    RQ2ChildEndpointRecord,
    WorkloadContract,
    RQ1ArmId,
    SeededRepairProtocol,
    SequentialATSolverProtocol,
    StopPolicy,
)
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated
from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.profiling.matrix_profile import profile_matrix

ProposerFactory = Callable[[str], FormalProposer]


@dataclass(frozen=True)
class _ArmRuntimeSpec:
    proposer: FormalProposer
    proposal_budget: int
    execution_budget: int
    visibility: HistoryVisibility
    stop_on_first_accepted: bool
    stop_policy: StopPolicy = "terminal"
    validate_setup_fingerprint: bool = True
    seeded_repair_protocol: SeededRepairProtocol | None = None
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None
    independent_candidate_width: int | None = None
    required_lifecycle: FormalLifecycleIntent | None = None
    required_lifecycle_schedule: tuple[FormalLifecycleIntent, ...] | None = None


def run_rq1_matched_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    proposer_factory: ProposerFactory,
    horizon: int,
    best_of_n_width: int | None = None,
    seeded_repair_protocol: SeededRepairProtocol | None = None,
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None,
    epsilon_b: float,
    worker_timeout_sec: float,
    random_seed: int,
    active_arms: list[RQ1ArmId] | None = None,
    fixed_action_response: str | None = None,
    retrieval_context_by_arm: dict[str, list[dict[str, Any]] | None] | None = None,
    retrieval_audit: dict[str, Any] | None = None,
    matrix_render_statistics: dict[str, Any] | None = None,
) -> FormalCampaignResult:
    """Run the budget-matched N-step RQ1 core plus one-step reference controls."""
    independent_width = best_of_n_width or horizon
    seeded_protocol = seeded_repair_protocol or SeededRepairProtocol(
        initial_width=independent_width,
        frontier_width=min(2, independent_width),
        repairs_per_branch=2,
    )
    sequential_protocol = sequential_atsolver_protocol or default_sequential_protocol()
    arms: dict[str, _ArmRuntimeSpec] = {
        "one_shot": _ArmRuntimeSpec(proposer_factory("one_shot"), 1, 1, "none", True),
        "independent_best_of_n": _ArmRuntimeSpec(
            proposer_factory("independent_best_of_n"),
            independent_width,
            independent_width,
            "none",
            False,
            stop_policy="independent_abstention",
            independent_candidate_width=independent_width,
        ),
        "state_only_sequential": _ArmRuntimeSpec(
            proposer_factory("state_only_sequential"),
            horizon,
            horizon,
            "state_only",
            False,
            stop_policy="trusted_admissibility",
        ),
        "scalar_sequential": _ArmRuntimeSpec(
            proposer_factory("scalar_sequential"),
            horizon,
            horizon,
            "scalar",
            False,
            stop_policy="trusted_admissibility",
        ),
        "structured_free_parent": _ArmRuntimeSpec(
            proposer_factory("structured_free_parent"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "best_of_n_seeded_atsolver": _ArmRuntimeSpec(
            proposer_factory("best_of_n_seeded_atsolver"),
            seeded_protocol.proposals_per_unit,
            seeded_protocol.proposals_per_unit,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            seeded_repair_protocol=seeded_protocol,
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "package_default": _ArmRuntimeSpec(PackageDefaultProposer(), 1, 1, "none", True),
        "scipy_sparse_direct_default": _ArmRuntimeSpec(
            SciPySparseDirectDefaultProposer(),
            1,
            1,
            "none",
            True,
        ),
        "fixed_gmres_no_pc": _ArmRuntimeSpec(FixedGmresNoPreconditionerProposer(), 1, 1, "none", True),
        "expert_rules": _ArmRuntimeSpec(ExpertRuleProposer(), 1, 1, "none", True),
        "random_legal_search": _ArmRuntimeSpec(
            RandomLegalProposer(seed=random_seed),
            horizon,
            horizon,
            "none",
            False,
            stop_policy="independent_abstention",
        ),
        "anchored_independent_best_of_n": _ArmRuntimeSpec(
            AnchoredCostAwareProposer(proposer_factory("anchored_independent_best_of_n")),
            horizon,
            horizon,
            "none",
            False,
            stop_policy="independent_abstention",
        ),
        "anchored_state_only_sequential": _ArmRuntimeSpec(
            AnchoredCostAwareProposer(proposer_factory("anchored_state_only_sequential")),
            horizon,
            horizon,
            "state_only",
            False,
            stop_policy="trusted_admissibility",
        ),
        "anchored_structured": _ArmRuntimeSpec(
            AnchoredCostAwareProposer(proposer_factory("anchored_structured")),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
        ),
        "channel_C": _ArmRuntimeSpec(proposer_factory("channel_C"), 1, 1, "none", True),
        "channel_D": _ArmRuntimeSpec(proposer_factory("channel_D"), 1, 1, "none", True),
        "channel_E": _ArmRuntimeSpec(proposer_factory("channel_E"), 1, 1, "none", True),
        "channel_G": _ArmRuntimeSpec(proposer_factory("channel_G"), 1, 1, "none", True),
        "fixed_expert": _ArmRuntimeSpec(
            NativeFixedExpertPortfolioProposer(),
            horizon,
            horizon,
            "none",
            False,
            stop_policy="independent_abstention",
            independent_candidate_width=horizon,
        ),
        "single_call": _ArmRuntimeSpec(proposer_factory("single_call"), 1, 1, "none", True),
        "full": _ArmRuntimeSpec(
            proposer_factory("full"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "no_rag": _ArmRuntimeSpec(
            proposer_factory("no_rag"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "knowledge": _ArmRuntimeSpec(
            proposer_factory("knowledge"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "knowledge_experience": _ArmRuntimeSpec(
            proposer_factory("knowledge_experience"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "static_text": _ArmRuntimeSpec(
            proposer_factory("static_text"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
        "knowledge_static_experience_control": _ArmRuntimeSpec(
            proposer_factory("knowledge_static_experience_control"),
            horizon,
            horizon,
            "structured",
            False,
            stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=sequential_protocol,
        ),
    }
    if fixed_action_response is not None:
        arms["scripted_ilu_k"] = _ArmRuntimeSpec(
            ScriptedFormalProposer(responses=[fixed_action_response]),
            1,
            1,
            "none",
            True,
        )
    selected = list(active_arms or DEFAULT_RQ1_ARMS)
    if len(set(selected)) != len(selected):
        raise ValueError("RQ1 active arms must be unique")
    unknown = sorted(set(selected) - set(arms))
    if unknown:
        raise ValueError(f"unknown RQ1 active arms: {unknown}")
    arms = {arm_id: arms[arm_id] for arm_id in selected}
    arm_results: dict[str, list[IsolatedFormalWorkloadResult]] = {}
    arm_order = _deterministic_arm_order(list(arms), campaign_id=campaign_id, seed=random_seed)
    for arm_id in arm_order:
        spec = arms[arm_id]
        arm_workload = workload.model_copy(
            update={
                "contract": _contract_with_budgets(
                    workload.contract,
                    proposal_budget=spec.proposal_budget,
                    execution_budget=spec.execution_budget,
                )
            }
        )
        arm_results[arm_id] = [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=arm_workload,
                proposer=spec.proposer,
                epsilon_b=epsilon_b,
                history_visibility=spec.visibility,
                stop_on_first_accepted=spec.stop_on_first_accepted,
                freeze_public_budget_state=arm_id
                in {"independent_best_of_n", "anchored_independent_best_of_n"},
                seeded_repair_protocol=spec.seeded_repair_protocol,
                sequential_atsolver_protocol=spec.sequential_atsolver_protocol,
                independent_candidate_width=spec.independent_candidate_width,
                stop_policy=spec.stop_policy,
                retrieved_experience=(retrieval_context_by_arm or {}).get(arm_id),
                matrix_render_statistics=matrix_render_statistics,
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        arm_results=arm_results,
        summaries=_summaries(
            "RQ1",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (
                    spec.proposal_budget,
                    spec.execution_budget,
                    "anchored_horizon_matched_search"
                    if arm_id
                    in {
                        "anchored_independent_best_of_n",
                        "anchored_state_only_sequential",
                        "anchored_structured",
                    }
                    else "horizon_matched_search"
                    if arm_id
                    in {
                        "independent_best_of_n",
                        "state_only_sequential",
                        "scalar_sequential",
                        "structured_free_parent",
                        "random_legal_search",
                    }
                    else SEEDED_SEQUENTIAL_BUDGET_CLASS
                    if arm_id == "best_of_n_seeded_atsolver"
                    else "fixed_native_expert_portfolio"
                    if arm_id == "fixed_expert"
                    else "one_step_reference",
                )
                for arm_id, spec in arms.items()
            },
        ),
        private_workloads=[workload],
        arm_execution_order=arm_order,
        retrieval_audit=(retrieval_audit or {
            "schema_version": "atsolver-contribution-context-audit-v1",
            "arms": {
                arm_id: getattr(spec.proposer, "context_audit", None)
                for arm_id, spec in arms.items()
                if getattr(spec.proposer, "context_audit", None) is not None
            },
        }
        ) if retrieval_audit is not None or any(
            getattr(spec.proposer, "context_audit", None) is not None
            for spec in arms.values()
        )
        else {},
    )


def run_f2_fixed_parent_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    fixed_parent_response: str,
    child_proposer_factory: ProposerFactory,
    placebo_public_result: dict[str, Any],
    epsilon_b: float,
    worker_timeout_sec: float,
    placebo_bank: FrozenPlaceboBank | None = None,
    placebo_source_provenance_sha256: str | None = None,
    arm_order_seed: int = 0,
) -> FormalCampaignResult:
    """Hold the parent fixed and vary only the child-visible feedback payload."""
    one_step_workload = workload.model_copy(
        update={"contract": _contract_with_budgets(workload.contract, proposal_budget=1, execution_budget=1)}
    )
    parent = run_formal_workload_isolated(
        run_id=f"{campaign_id}:fixed_parent",
        protocol_sha256=protocol_sha256,
        arm_id="f2_fixed_parent",
        workload=one_step_workload,
        proposer=ScriptedFormalProposer(responses=[fixed_parent_response]),
        epsilon_b=epsilon_b,
        worker_timeout_sec=worker_timeout_sec,
    )
    if parent.result is None or not parent.result.run.proposals:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            arm_results={"fixed_parent": [parent]},
            summaries=_summaries(
                "RQ2_F2",
                workload.workload_id,
                {"fixed_parent": [parent]},
                arm_design={"fixed_parent": (1, 1, "fixed_parent_anchor")},
            ),
            integrity_violations=["fixed_parent_did_not_produce_a_charged_proposal"],
            private_workloads=[workload],
            arm_execution_order=["fixed_parent"],
        )
    if (
        not parent.result.private_proposals
        or parent.result.private_proposals[0].proposal.action is None
        or not parent.result.run.executions
    ):
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            arm_results={"fixed_parent": [parent]},
            summaries=_summaries(
                "RQ2_F2",
                workload.workload_id,
                {"fixed_parent": [parent]},
                arm_design={"fixed_parent": (1, 1, "fixed_parent_anchor")},
            ),
            integrity_violations=["fixed_parent_did_not_produce_an_executed_action"],
            private_workloads=[workload],
            arm_execution_order=["fixed_parent"],
        )
    parent_proposal = parent.result.private_proposals[0].proposal
    parent_artifact = _freeze_fixed_parent_artifact(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        workload=one_step_workload,
        parent=parent,
    )
    if not _verify_fixed_parent_artifact(parent_artifact):
        raise ValueError("fixed parent artifact hash verification failed")
    ineligibility_reason = _fixed_parent_ineligibility_reason(
        parent_satisfied=parent.result.satisfied,
        trusted_outcome=parent_artifact.trusted_outcome,
    )
    if ineligibility_reason is not None:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            arm_results={"fixed_parent": [parent]},
            summaries=_summaries(
                "RQ2_F2",
                workload.workload_id,
                {"fixed_parent": [parent]},
                arm_design={"fixed_parent": (1, 1, "fixed_parent_anchor")},
            ),
            eligibility_status="ineligible",
            eligibility_reason=ineligibility_reason,
            private_workloads=[workload],
            arm_execution_order=["fixed_parent"],
            fixed_parent_artifact=parent_artifact,
        )
    public_result = parent_artifact.trusted_outcome
    if placebo_bank is not None:
        placebo_record = select_matched_placebo_record(
            bank=placebo_bank,
            workload=workload,
            trusted_parent_outcome=public_result,
            campaign_id=campaign_id,
        )
        placebo = {
            **placebo_record.public_feedback,
            "source_sha256": placebo_record.record_sha256,
        }
        placebo_record_sha256 = placebo_record.record_sha256
        declared_placebo_source = placebo_record.source_provenance_sha256
        placebo_bank_sha256 = placebo_bank.bank_sha256
    else:
        # Scripted development tests may inject a real disjoint feedback row
        # directly. Claim-bearing plans must bind a frozen bank at preflight.
        placebo = dict(placebo_public_result)
        declared_placebo_source = placebo_source_provenance_sha256 or str(
            placebo.get("source_sha256") or canonical_sha256(placebo)
        )
        placebo_record_sha256 = canonical_sha256(placebo)
        placebo["source_sha256"] = placebo_record_sha256
        placebo_bank_sha256 = None
    payloads = [
        build_feedback_payload(
            arm=arm,  # type: ignore[arg-type]
            parent_artifact_sha256=parent_artifact.artifact_sha256,
            parent_action_sha256=parent_artifact.parent_action_sha256,
            parent_outcome_sha256=parent_artifact.trusted_outcome_sha256,
            public_result=public_result,
            placebo_result=placebo if arm == "placebo_structured" else None,
        )
        for arm in ("none", "scalar", "structured", "placebo_structured")
    ]
    violations = validate_feedback_balance(payloads)
    if not declared_placebo_source:
        violations.append("placebo_provenance_missing")
    if str(placebo.get("source_sha256")) != placebo_record_sha256:
        violations.append("placebo_provenance_binding_mismatch")
    if declared_placebo_source in set(workload.provenance_sha256s):
        violations.append("placebo_evaluation_provenance_overlap")
    arm_results: dict[str, list[IsolatedFormalWorkloadResult]] = {"fixed_parent": [parent]}
    payload_by_arm = {f"f2_{payload.arm}": payload for payload in payloads}
    child_order = _deterministic_arm_order(
        list(payload_by_arm), campaign_id=campaign_id, seed=arm_order_seed
    )
    for arm_id in child_order:
        payload = payload_by_arm[arm_id]
        initial_history = [
            {
                # Every child sees the same public parent policy. The randomized
                # intervention below is the only child-visible difference.
                "action": parent_proposal.action.model_dump(mode="json", exclude_none=True),
                "lifecycle": parent_proposal.lifecycle.model_dump(mode="json", exclude_none=True),
                "feedback_intervention": payload.payload,
            }
        ]
        arm_results[arm_id] = [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=one_step_workload,
                proposer=child_proposer_factory(arm_id),
                epsilon_b=epsilon_b,
                initial_public_history=initial_history,
                history_visibility="none",
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    rq2_analysis = _rq2_campaign_analysis(
        parent_artifact=parent_artifact,
        arm_results=arm_results,
        placebo_bank_sha256=placebo_bank_sha256,
        placebo_record_sha256=placebo_record_sha256,
        placebo_source_provenance_sha256=declared_placebo_source,
    )
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        arm_results=arm_results,
        summaries=_summaries(
            "RQ2_F2",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (1, 1, "fixed_parent_anchor" if arm_id == "fixed_parent" else "fixed_parent_child")
                for arm_id in arm_results
            },
        ),
        eligibility_status="eligible",
        eligibility_reason="prespecified_parent_failed_contract",
        integrity_violations=violations,
        private_workloads=[one_step_workload],
        arm_execution_order=["fixed_parent", *child_order],
        fixed_parent_artifact=parent_artifact,
        rq2_analysis=rq2_analysis,
    )


def _freeze_fixed_parent_artifact(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    parent: IsolatedFormalWorkloadResult,
) -> FixedParentArtifact:
    result = parent.result
    if result is None or not result.private_proposals or not result.run.executions:
        raise ValueError("fixed parent artifact requires one trusted parent execution")
    proposal = result.private_proposals[0].proposal
    if proposal.action is None:
        raise ValueError("fixed parent artifact requires one typed action")
    action_sha256 = formal_proposal_sha256(proposal)
    charged_hashes = set(result.run.proposals[0].proposed_action_sha256s)
    if action_sha256 not in charged_hashes:
        raise ValueError("fixed parent action hash does not match the charged proposal")
    trusted_outcome = dict(result.terminal_feedback)
    payload = {
        "schema_version": "atsolver.rq2-fixed-parent.v1",
        "status": "frozen",
        "campaign_id": campaign_id,
        "protocol_sha256": protocol_sha256,
        "workload_id": workload.workload_id,
        "contract_id": workload.contract.contract_id,
        "parent_action_sha256": action_sha256,
        "parent_action": proposal.model_dump(mode="json"),
        "trusted_outcome_sha256": canonical_sha256(trusted_outcome),
        "trusted_outcome": trusted_outcome,
        "parent_run_record_sha256": canonical_sha256(result.run),
    }
    return FixedParentArtifact(
        **payload,
        artifact_sha256=canonical_sha256(payload),
    )


def _fixed_parent_ineligibility_reason(
    *,
    parent_satisfied: bool,
    trusted_outcome: dict[str, Any],
) -> str | None:
    """Exclude parent states that cannot support a next-action intervention."""

    if parent_satisfied:
        return "prespecified_parent_satisfied_contract"
    if bool(trusted_outcome.get("stop_recommended", False)):
        return "prespecified_parent_trusted_terminal"
    return None


def _rq2_campaign_analysis(
    *,
    parent_artifact: FixedParentArtifact,
    arm_results: dict[str, list[IsolatedFormalWorkloadResult]],
    placebo_bank_sha256: str | None,
    placebo_record_sha256: str,
    placebo_source_provenance_sha256: str,
) -> RQ2CampaignAnalysis:
    parent_residual = _finite_float(
        parent_artifact.trusted_outcome.get("true_relative_residual")
    )
    children: list[RQ2ChildEndpointRecord] = []
    for arm_id in (
        "f2_none",
        "f2_scalar",
        "f2_structured",
        "f2_placebo_structured",
    ):
        isolated_rows = arm_results.get(arm_id) or []
        result = isolated_rows[0].result if isolated_rows else None
        proposals = result.run.proposals if result is not None else []
        charge = proposals[0] if proposals else None
        private = result.private_proposals[0].proposal if result and result.private_proposals else None
        child_residual = _finite_float(
            result.terminal_feedback.get("true_relative_residual")
            if result is not None
            else None
        )
        reduction = (
            parent_residual - child_residual
            if parent_residual is not None and child_residual is not None
            else None
        )
        reduction_factor = (
            parent_residual / child_residual
            if parent_residual is not None
            and child_residual is not None
            and child_residual > 0.0
            else None
        )
        children.append(
            RQ2ChildEndpointRecord(
                arm_id=arm_id,  # type: ignore[arg-type]
                child_trusted_acceptance=bool(result and result.satisfied),
                proposal_valid=bool(charge and charge.parse_status == "valid"),
                proposal_legal=bool(charge and charge.legality_status == "legal"),
                proposal_affordable=bool(charge and charge.affordable is True),
                proposal_nonduplicate=bool(
                    charge
                    and charge.parse_status == "valid"
                    and charge.legality_status == "legal"
                    and not charge.duplicate
                ),
                branch_changed=(
                    action_branch_changed(parent_artifact.parent_action, private)
                    if private is not None
                    else None
                ),
                diagnosis_relevant_change=(
                    diagnosis_relevant_action_change(
                        parent=parent_artifact.parent_action,
                        child=private,
                        trusted_parent_outcome=parent_artifact.trusted_outcome,
                    )
                    if private is not None
                    else None
                ),
                residual_reduction=reduction,
                residual_reduction_factor=reduction_factor,
                child_numerical_cost_sec=(
                    result.cost_summary.charged_search_numerical_cost_sec
                    if result is not None
                    else None
                ),
            )
        )
    return RQ2CampaignAnalysis(
        parent_artifact_sha256=parent_artifact.artifact_sha256,
        placebo_bank_sha256=placebo_bank_sha256,
        placebo_record_sha256=placebo_record_sha256,
        placebo_source_provenance_sha256=placebo_source_provenance_sha256,
        children=children,
    )


def _verify_fixed_parent_artifact(artifact: FixedParentArtifact) -> bool:
    payload = artifact.model_dump(mode="json")
    observed = str(payload.pop("artifact_sha256"))
    return observed == canonical_sha256(payload)


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    return parsed if parsed == parsed and abs(parsed) != float("inf") else None


def run_rq3_m_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    fixed_action_response: str,
    lifecycle_proposer: FormalProposer,
    joint_proposer_factory: ProposerFactory | None = None,
    joint_horizon: int = 4,
    best_of_n_width: int | None = None,
    seeded_repair_protocol: SeededRepairProtocol | None = None,
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None,
    rq3_control_proposers: dict[str, FormalProposer] | None = None,
    epsilon_b: float,
    worker_timeout_sec: float,
    arm_order_seed: int = 0,
    active_arms: list[str] | None = None,
) -> FormalCampaignResult:
    """Run the primary M portfolio comparison and lifecycle accounting checks."""
    if workload.contract.regime != "M":
        raise ValueError("RQ3-M requires a Regime M workload")
    independent_width = best_of_n_width or joint_horizon
    seeded_protocol = seeded_repair_protocol or SeededRepairProtocol(
        initial_width=independent_width,
        frontier_width=min(2, independent_width),
        repairs_per_branch=2,
    )
    sequential_protocol = sequential_atsolver_protocol or default_sequential_protocol()
    native_platform = workload.contract.execution_platform == NATIVE_EXECUTION_PLATFORM
    arms: dict[str, _ArmRuntimeSpec] = {
        "package_default": _ArmRuntimeSpec(PackageDefaultProposer(), 1, 1, "none", True),
        "lifecycle_aware": _ArmRuntimeSpec(lifecycle_proposer, 1, 1, "none", True),
    }
    if not native_platform:
        arms.update(
            {
                "fixed_gmres_no_pc": _ArmRuntimeSpec(
                    FixedGmresNoPreconditionerProposer(), 1, 1, "none", True
                ),
                "expert_rules": _ArmRuntimeSpec(ExpertRuleProposer(), 1, 1, "none", True),
                "random_legal_search": _ArmRuntimeSpec(
                    RandomLegalProposer(seed=arm_order_seed),
                    joint_horizon,
                    joint_horizon,
                    "none",
                    False,
                    stop_policy="independent_abstention",
                ),
                "rebuild_every_rhs": _ArmRuntimeSpec(
                    ScriptedFormalProposer(
                        responses=[
                            _response_with_lifecycle(
                                fixed_action_response, "zero", "rebuild"
                            )
                        ]
                    ),
                    1,
                    1,
                    "none",
                    False,
                    validate_setup_fingerprint=False,
                ),
                "library_default_reuse": _ArmRuntimeSpec(
                    ScriptedFormalProposer(
                        responses=[
                            _response_with_lifecycle(
                                fixed_action_response, "zero", "reuse_same_matrix"
                            )
                        ]
                    ),
                    1,
                    1,
                    "none",
                    False,
                    validate_setup_fingerprint=False,
                ),
                "validated_setup_reuse": _ArmRuntimeSpec(
                    ScriptedFormalProposer(
                        responses=[
                            _response_with_lifecycle(
                                fixed_action_response, "zero", "reuse_same_matrix"
                            )
                        ]
                    ),
                    1,
                    1,
                    "none",
                    False,
                ),
            }
        )
    if joint_proposer_factory is not None:
        arms.update(
            {
                "joint_one_shot": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_one_shot"),
                    1,
                    1,
                    "none",
                    True,
                ),
                "one_shot_lifecycle_aware": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_one_shot"),
                    1,
                    1,
                    "none",
                    True,
                ),
                "joint_independent_best_of_n": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_independent_best_of_n"),
                    independent_width,
                    independent_width,
                    "none",
                    False,
                    stop_policy="independent_abstention",
                    independent_candidate_width=independent_width,
                ),
                "joint_structured": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_structured"),
                    joint_horizon,
                    joint_horizon,
                    "structured",
                    False,
                    stop_policy="trusted_admissibility",
                    sequential_atsolver_protocol=sequential_protocol,
                ),
                "atsolver": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_structured"),
                    joint_horizon,
                    joint_horizon,
                    "structured",
                    False,
                    stop_policy="trusted_admissibility",
                    sequential_atsolver_protocol=sequential_protocol,
                ),
                "joint_seeded_atsolver": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3m_joint_seeded_atsolver"),
                    seeded_protocol.proposals_per_unit,
                    seeded_protocol.proposals_per_unit,
                    "structured",
                    False,
                    stop_policy="trusted_admissibility",
                    seeded_repair_protocol=seeded_protocol,
                    sequential_atsolver_protocol=sequential_protocol,
                ),
            }
        )
    if rq3_control_proposers:
        for arm_id, proposer in rq3_control_proposers.items():
            if arm_id == "model_based_search":
                arms[arm_id] = _ArmRuntimeSpec(
                    proposer,
                    joint_horizon,
                    joint_horizon,
                    "scalar",
                    False,
                    stop_policy="trusted_admissibility",
                )
            elif arm_id in {"frozen_expert_break_even", "supervised_ranker"}:
                arms[arm_id] = _ArmRuntimeSpec(
                    proposer,
                    joint_horizon,
                    joint_horizon,
                    "state_only",
                    False,
                    stop_policy="independent_abstention",
                )
            else:
                arms[arm_id] = _ArmRuntimeSpec(proposer, 1, 1, "none", True)
    if native_platform:
        per_rhs_response = _response_with_native_batch(
            fixed_action_response,
            rhs_per_setup=1,
            native_rhs_block_size=1,
        )
        full_batch_response = _response_with_native_batch(
            fixed_action_response,
            rhs_per_setup=workload.contract.rhs_count,
            native_rhs_block_size=(
                workload.contract.rhs_count
                if _native_response_backend(fixed_action_response)
                == "superlu_serial_session"
                else 1
            ),
        )
        arms.update(
            {
            "native_setup_per_rhs": _ArmRuntimeSpec(
                ScriptedFormalProposer(responses=[per_rhs_response]),
                1,
                1,
                "none",
                False,
            ),
            "rebuild_every_rhs": _ArmRuntimeSpec(
                NativeRQ3MPortfolioProposer(
                    action_id="gmres_amg",
                    rebuild_every_rhs=True,
                ),
                1,
                1,
                "none",
                False,
            ),
            "native_full_batch": _ArmRuntimeSpec(
                ScriptedFormalProposer(responses=[full_batch_response]),
                1,
                1,
                "none",
                True,
            ),
            "native_full_batch_verified_rhs_warm_start": _ArmRuntimeSpec(
                ScriptedFormalProposer(
                    responses=[
                        _response_with_lifecycle(
                            full_batch_response,
                            "previous_verified_else_zero",
                            "build",
                        )
                    ]
                ),
                1,
                1,
                "none",
                True,
            ),
            }
        )
    if active_arms is None:
        active_arms = (
            [
                "native_setup_per_rhs",
                "native_full_batch",
                "native_full_batch_verified_rhs_warm_start",
                "lifecycle_aware",
            ]
            if native_platform
            else [
                "rebuild_every_rhs",
                "library_default_reuse",
                "validated_setup_reuse",
                "lifecycle_aware",
            ]
        )
        if joint_proposer_factory is not None:
            active_arms.extend(
                ["joint_independent_best_of_n", "joint_structured"]
            )
    arms = _select_experiment_arms(arms, active_arms, research_question="RQ3_M")
    campaign_workload = workload.model_copy(
        update={
            "contract": _contract_with_budgets(
                workload.contract,
                proposal_budget=max(spec.proposal_budget for spec in arms.values()),
                execution_budget=max(spec.execution_budget for spec in arms.values()),
            )
        }
    )
    arm_order = _deterministic_arm_order(list(arms), campaign_id=campaign_id, seed=arm_order_seed)
    arm_results = {}
    for arm_id in arm_order:
        spec = arms[arm_id]
        arm_workload = workload.model_copy(
            update={
                "contract": _contract_with_budgets(
                    workload.contract,
                    proposal_budget=spec.proposal_budget,
                    execution_budget=spec.execution_budget,
                )
            }
        )
        arm_results[arm_id] = [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=arm_workload,
                proposer=spec.proposer,
                epsilon_b=epsilon_b,
                validate_setup_fingerprint=spec.validate_setup_fingerprint,
                history_visibility=spec.visibility,
                stop_on_first_accepted=spec.stop_on_first_accepted,
                freeze_public_budget_state=arm_id == "joint_independent_best_of_n",
                seeded_repair_protocol=spec.seeded_repair_protocol,
                sequential_atsolver_protocol=spec.sequential_atsolver_protocol,
                stop_policy=spec.stop_policy,
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        arm_results=arm_results,
        summaries=_summaries(
            "RQ3_M",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (
                    arms[arm_id].proposal_budget,
                    arms[arm_id].execution_budget,
                    joint_search_budget_class(arm_id)
                    if arm_id.startswith("joint_")
                    else "horizon_matched_sequential_feedback"
                    if arm_id == "atsolver"
                    else "horizon_matched_model_search"
                    if arm_id == "model_based_search"
                    else "horizon_matched_frozen_portfolio"
                    if arm_id in {"frozen_expert_break_even", "supervised_ranker"}
                    else "one_step_configuration_reference"
                    if arm_id in {
                        "package_default",
                        "one_shot_lifecycle_aware",
                    }
                    else "accounting_check"
                    if arm_id == "rebuild_every_rhs"
                    else "matched_lifecycle",
                )
                for arm_id in arm_results
            },
        ),
        private_workloads=[campaign_workload],
        arm_execution_order=arm_order,
    )


def run_rq3_q_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    fixed_action_response: str,
    policy_carryover_proposer: FormalProposer,
    carryover_rebuild_proposer: FormalProposer,
    joint_proposer_factory: ProposerFactory | None = None,
    joint_horizon: int = 4,
    best_of_n_width: int | None = None,
    seeded_repair_protocol: SeededRepairProtocol | None = None,
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None,
    prespecified_rebuild_rule: str,
    epsilon_b: float,
    worker_timeout_sec: float,
    arm_order_seed: int = 0,
    active_arms: list[str] | None = None,
) -> FormalCampaignResult:
    """Compare Q cold, verified warm start, and provider-selected carryover policies."""
    if workload.contract.regime != "Q":
        raise ValueError("RQ3-Q requires a Regime Q workload")
    if prespecified_rebuild_rule != "rebuild_each_system":
        raise ValueError("only the implemented rebuild_each_system Q rule may enter formal execution")
    sequence_length = workload.contract.system_count
    independent_width = best_of_n_width or joint_horizon
    seeded_protocol = seeded_repair_protocol or SeededRepairProtocol(
        initial_width=independent_width,
        frontier_width=min(2, independent_width),
        repairs_per_branch=2,
    )
    sequential_protocol = sequential_atsolver_protocol or default_sequential_protocol()
    sequence_workload = workload.model_copy(
        update={
            "contract": _contract_with_budgets(
                workload.contract,
                proposal_budget=sequence_length,
                execution_budget=sequence_length,
            )
        }
    )
    native_platform = workload.contract.execution_platform == NATIVE_EXECUTION_PLATFORM
    arms: dict[str, _ArmRuntimeSpec] = {
        "package_default": _ArmRuntimeSpec(
            PackageDefaultProposer(),
            sequence_length,
            sequence_length,
            "none",
            False,
        ),
    }
    setup_operation = "build" if native_platform else "rebuild"
    if native_platform:
        native_rhs_block_size = (
            workload.contract.rhs_count
            if _native_response_backend(fixed_action_response)
            == "superlu_serial_session"
            else 1
        )
        batch_response = _response_with_native_batch(
            fixed_action_response,
            rhs_per_setup=workload.contract.rhs_count,
            native_rhs_block_size=native_rhs_block_size,
        )
    else:
        native_rhs_block_size = 1
        batch_response = fixed_action_response
    cold_response = _response_with_lifecycle(
        batch_response,
        "zero",
        setup_operation,
    )
    warm_response = _response_with_lifecycle(
        batch_response,
        "previous_verified_solution",
        setup_operation,
    )
    cold_lifecycle = FormalLifecycleIntent(
        initial_guess="zero",
        setup_operation=setup_operation,
        rhs_per_setup=workload.contract.rhs_count if native_platform else 1,
        native_rhs_block_size=native_rhs_block_size,
    )
    warm_lifecycle = cold_lifecycle.model_copy(
        update={"initial_guess": "previous_verified_solution"}
    )
    warm_schedule = (cold_lifecycle,) + (warm_lifecycle,) * max(
        0, sequence_length - 1
    )
    q_setup_reuse_lifecycle = warm_lifecycle.model_copy(
        update={"setup_operation": "reuse_previous_matrix"}
    )
    q_recycling_lifecycle = q_setup_reuse_lifecycle.model_copy(
        update={"krylov_recycle_dimension": 8}
    )
    setup_reuse_schedule = (cold_lifecycle,) + (q_setup_reuse_lifecycle,) * max(
        0, sequence_length - 1
    )
    recycling_schedule = (cold_lifecycle,) + (q_recycling_lifecycle,) * max(
        0, sequence_length - 1
    )
    arms.update(
        {
            "cold_static": _ArmRuntimeSpec(
                ScriptedFormalProposer(responses=[cold_response] * sequence_length),
                sequence_length,
                sequence_length,
                "none",
                False,
                required_lifecycle_schedule=(cold_lifecycle,) * sequence_length,
            ),
            "warm_start": _ArmRuntimeSpec(
                ScriptedFormalProposer(
                    responses=[cold_response]
                    + [warm_response] * max(0, sequence_length - 1)
                ),
                sequence_length,
                sequence_length,
                "none",
                False,
                required_lifecycle_schedule=warm_schedule,
            ),
            "policy_carryover": _ArmRuntimeSpec(
                policy_carryover_proposer,
                sequence_length,
                sequence_length,
                "state_only",
                True,
                required_lifecycle_schedule=(cold_lifecycle,) * sequence_length,
            ),
            "carryover_prespecified_rebuild": _ArmRuntimeSpec(
                carryover_rebuild_proposer,
                sequence_length,
                sequence_length,
                "state_only",
                True,
                required_lifecycle_schedule=warm_schedule,
            ),
        }
    )
    if native_platform and _native_response_backend(fixed_action_response) == "hypre_native_session":
        setup_reuse_response = _response_with_lifecycle(
            batch_response,
            "previous_verified_solution",
            "reuse_previous_matrix",
        )
        recycling_response = _response_with_lifecycle(
            batch_response,
            "previous_verified_solution",
            "reuse_previous_matrix",
            krylov_recycle_dimension=8,
        )
        arms.update(
            {
                "cross_matrix_setup_reuse": _ArmRuntimeSpec(
                    ScriptedFormalProposer(
                        responses=[cold_response]
                        + [setup_reuse_response] * max(0, sequence_length - 1)
                    ),
                    sequence_length,
                    sequence_length,
                    "none",
                    False,
                    required_lifecycle_schedule=setup_reuse_schedule,
                ),
                "setup_reuse_krylov_recycling": _ArmRuntimeSpec(
                    ScriptedFormalProposer(
                        responses=[cold_response]
                        + [recycling_response] * max(0, sequence_length - 1)
                    ),
                    sequence_length,
                    sequence_length,
                    "none",
                    False,
                    required_lifecycle_schedule=recycling_schedule,
                ),
            }
        )
    if not native_platform:
        arms.update(
            {
                "fixed_gmres_no_pc": _ArmRuntimeSpec(
                    FixedGmresNoPreconditionerProposer(),
                    sequence_length,
                    sequence_length,
                    "none",
                    False,
                ),
                "expert_rules": _ArmRuntimeSpec(
                    ExpertRuleProposer(), sequence_length, sequence_length, "none", False
                ),
                "random_legal_search": _ArmRuntimeSpec(
                    RandomLegalProposer(seed=arm_order_seed),
                    sequence_length + joint_horizon,
                    sequence_length + joint_horizon,
                    "none",
                    False,
                    stop_policy="independent_abstention",
                ),
            }
        )
    if joint_proposer_factory is not None:
        arms.update(
            {
                "joint_one_shot": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3q_joint_one_shot"),
                    sequence_length,
                    sequence_length,
                    "none",
                    False,
                ),
                "joint_independent_best_of_n": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3q_joint_independent_best_of_n"),
                    sequence_length * independent_width,
                    sequence_length * independent_width,
                    "none",
                    False,
                    stop_policy="independent_abstention",
                    independent_candidate_width=independent_width,
                ),
                "joint_structured": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3q_joint_structured"),
                    sequence_length + joint_horizon,
                    sequence_length + joint_horizon,
                    "structured",
                    False,
                    stop_policy="trusted_admissibility",
                    sequential_atsolver_protocol=sequential_protocol,
                ),
                "joint_seeded_atsolver": _ArmRuntimeSpec(
                    joint_proposer_factory("rq3q_joint_seeded_atsolver"),
                    sequence_length * seeded_protocol.proposals_per_unit,
                    sequence_length * seeded_protocol.proposals_per_unit,
                    "structured",
                    False,
                    stop_policy="trusted_admissibility",
                    seeded_repair_protocol=seeded_protocol,
                    sequential_atsolver_protocol=sequential_protocol,
                ),
            }
        )
    if active_arms is None:
        active_arms = [
            "cold_static",
            "warm_start",
            "policy_carryover",
            "carryover_prespecified_rebuild",
        ]
        if native_platform:
            active_arms.extend(
                ["cross_matrix_setup_reuse", "setup_reuse_krylov_recycling"]
            )
        if joint_proposer_factory is not None:
            active_arms.extend(
                ["joint_independent_best_of_n", "joint_structured"]
            )
    arms = _select_experiment_arms(arms, active_arms, research_question="RQ3_Q")
    arm_order = _deterministic_arm_order(list(arms), campaign_id=campaign_id, seed=arm_order_seed)
    arm_results = {}
    for arm_id in arm_order:
        spec = arms[arm_id]
        arm_workload = workload.model_copy(
            update={
                "contract": _contract_with_budgets(
                    workload.contract,
                    proposal_budget=spec.proposal_budget,
                    execution_budget=spec.execution_budget,
                )
            }
        )
        arm_results[arm_id] = [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=arm_workload,
                proposer=spec.proposer,
                epsilon_b=epsilon_b,
                required_lifecycle=spec.required_lifecycle,
                required_lifecycle_schedule=spec.required_lifecycle_schedule,
                history_visibility=spec.visibility,
                stop_on_first_accepted=spec.stop_on_first_accepted,
                freeze_public_budget_state=arm_id == "joint_independent_best_of_n",
                seeded_repair_protocol=spec.seeded_repair_protocol,
                sequential_atsolver_protocol=spec.sequential_atsolver_protocol,
                independent_candidate_width=spec.independent_candidate_width,
                stop_policy=spec.stop_policy,
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        arm_results=arm_results,
        summaries=_summaries(
            "RQ3_Q",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (
                    arms[arm_id].proposal_budget,
                    arms[arm_id].execution_budget,
                    joint_search_budget_class(arm_id)
                    if arm_id.startswith("joint_")
                    else "matched_sequence_lifecycle",
                )
                for arm_id in arm_results
            },
        ),
        private_workloads=[sequence_workload],
        arm_execution_order=arm_order,
    )


def _select_experiment_arms(arms: dict, active_arms: list[str] | None, *, research_question: str) -> dict:
    if active_arms is None:
        return arms
    if not active_arms:
        raise ValueError(f"{research_question} active arms cannot be empty")
    if len(set(active_arms)) != len(active_arms):
        raise ValueError(f"{research_question} active arms must be unique")
    unknown = sorted(set(active_arms) - set(arms))
    if unknown:
        raise ValueError(f"unknown {research_question} active arms: {unknown}")
    return {arm_id: arms[arm_id] for arm_id in active_arms}


def run_rq4_frozen_retrieval_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    corpus: FrozenExperienceCorpus,
    evaluation_provenance_sha256s: set[str],
    evaluation_provenance_block_sha256s: set[str],
    proposer_factory: ProposerFactory,
    retrieval_limit: int,
    seed: int,
    epsilon_b: float,
    worker_timeout_sec: float,
) -> FormalCampaignResult:
    """Run the teacher-specified retrieval-off and compatible frozen-card arms."""
    violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=evaluation_provenance_sha256s,
        evaluation_provenance_block_sha256s=evaluation_provenance_block_sha256s,
    )
    if violations:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            arm_results={},
            summaries=[],
            integrity_violations=violations,
            private_workloads=[workload],
        )
    case = materialize_case(workload.case_specs[0])
    query = project_workload_card(
        profile=profile_matrix(case),
        constraint_metadata=[case.metadata],
        contract=workload.contract,
        remaining_proposals=workload.contract.proposal_budget,
        remaining_executions=workload.contract.trusted_execution_budget,
    )
    compatible, compatible_ids, compatible_audit = select_frozen_experience_with_audit(
        corpus=corpus,
        query=query,
        condition="compatible",
        limit=retrieval_limit,
        seed=seed,
    )
    if len(compatible) != retrieval_limit:
        violations.append(
            f"rq4_insufficient_compatible_cards:{len(compatible)}:{retrieval_limit}"
        )
    experience_by_condition = {
        "off": None,
        "compatible": compatible,
    }
    retrieval_audit = {
        "schema_version": "atsolver.rq4-retrieval-audit.v1",
        "corpus_sha256": corpus.corpus_sha256,
        "retrieval_limit": retrieval_limit,
        "compatible": compatible_audit,
        "online_updates_allowed": corpus.online_updates_allowed,
    }
    if violations:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            arm_results={},
            summaries=[],
            integrity_violations=sorted(set(violations)),
            private_workloads=[workload],
            retrieval_audit=retrieval_audit,
        )
    arm_results = {}
    condition_order = _deterministic_arm_order(
        ["off", "compatible"], campaign_id=campaign_id, seed=seed
    )
    for condition in condition_order:
        arm_id = f"rq4_{condition}"
        experience = experience_by_condition[condition]
        arm_results[arm_id] = [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=workload,
                proposer=proposer_factory(arm_id),
                epsilon_b=epsilon_b,
                retrieved_experience=experience,
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        arm_results=arm_results,
        summaries=_summaries(
            "RQ4",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (
                    workload.contract.proposal_budget,
                    workload.contract.trusted_execution_budget,
                    "matched_retrieval",
                )
                for arm_id in arm_results
            },
        ),
        integrity_violations=violations,
        private_workloads=[workload],
        arm_execution_order=[f"rq4_{condition}" for condition in condition_order],
        retrieval_audit=retrieval_audit,
    )


def run_frozen_rag_deployment_campaign(
    *,
    campaign_id: str,
    protocol_sha256: str,
    workload: FormalWorkload,
    corpus: FrozenExperienceCorpus,
    query_provenance_sha256s: set[str],
    query_provenance_block_sha256s: set[str],
    proposer: FormalProposer,
    retrieval_limit: int,
    seed: int,
    epsilon_b: float,
    worker_timeout_sec: float,
) -> FormalCampaignResult:
    """Run one compatible frozen-RAG arm as non-efficacy deployment evidence."""
    violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=query_provenance_sha256s,
        evaluation_provenance_block_sha256s=query_provenance_block_sha256s,
    )
    if not query_provenance_sha256s:
        violations.append("rag_deployment_query_provenance_missing")
    if not query_provenance_block_sha256s:
        violations.append("rag_deployment_query_provenance_block_missing")
    if violations:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            evidence_tier="development",
            arm_results={},
            summaries=[],
            eligibility_status="ineligible",
            eligibility_reason="single_arm_deployment_not_rq4_efficacy",
            integrity_violations=sorted(set(violations)),
            private_workloads=[workload],
            retrieval_audit={
                "schema_version": "atsolver.rag-deployment-retrieval-audit.v1",
                "corpus_sha256": corpus.corpus_sha256,
                "retrieval_limit": retrieval_limit,
                "online_updates_allowed": corpus.online_updates_allowed,
                "claim_boundary": "single_arm_deployment_not_rq4_efficacy",
            },
        )
    case = materialize_case(workload.case_specs[0])
    query = project_workload_card(
        profile=profile_matrix(case),
        constraint_metadata=[case.metadata],
        contract=workload.contract,
        remaining_proposals=workload.contract.proposal_budget,
        remaining_executions=workload.contract.trusted_execution_budget,
    )
    compatible, _compatible_ids, compatible_audit = (
        select_frozen_experience_with_audit(
            corpus=corpus,
            query=query,
            condition="compatible",
            limit=retrieval_limit,
            seed=seed,
        )
    )
    if len(compatible) != retrieval_limit:
        violations.append(
            f"rag_deployment_insufficient_compatible_cards:{len(compatible)}:{retrieval_limit}"
        )
    retrieval_audit = {
        "schema_version": "atsolver.rag-deployment-retrieval-audit.v1",
        "corpus_sha256": corpus.corpus_sha256,
        "retrieval_limit": retrieval_limit,
        "compatible": compatible_audit,
        "online_updates_allowed": corpus.online_updates_allowed,
        "claim_boundary": "single_arm_deployment_not_rq4_efficacy",
    }
    if violations:
        return FormalCampaignResult(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            evidence_tier="development",
            arm_results={},
            summaries=[],
            eligibility_status="ineligible",
            eligibility_reason="single_arm_deployment_not_rq4_efficacy",
            integrity_violations=sorted(set(violations)),
            private_workloads=[workload],
            retrieval_audit=retrieval_audit,
        )

    arm_id = "rag_compatible_deployment"
    arm_results = {
        arm_id: [
            run_formal_workload_isolated(
                run_id=f"{campaign_id}:{arm_id}",
                protocol_sha256=protocol_sha256,
                arm_id=arm_id,
                workload=workload,
                proposer=proposer,
                epsilon_b=epsilon_b,
                retrieved_experience=compatible,
                worker_timeout_sec=worker_timeout_sec,
            )
        ]
    }
    return FormalCampaignResult(
        campaign_id=campaign_id,
        protocol_sha256=protocol_sha256,
        evidence_tier="development",
        arm_results=arm_results,
        summaries=_summaries(
            "RQ4",
            workload.workload_id,
            arm_results,
            arm_design={
                arm_id: (
                    workload.contract.proposal_budget,
                    workload.contract.trusted_execution_budget,
                    "compatible_only_deployment",
                )
            },
        ),
        eligibility_status="ineligible",
        eligibility_reason="single_arm_deployment_not_rq4_efficacy",
        private_workloads=[workload],
        arm_execution_order=[arm_id],
        retrieval_audit=retrieval_audit,
    )


def _deterministic_arm_order(arm_ids: list[str], *, campaign_id: str, seed: int) -> list[str]:
    """Return a replayable permutation independent of Python hash randomization."""
    order = list(arm_ids)
    digest = canonical_sha256(
        {"rule": "sha256_campaign_seed_permutation_v1", "campaign_id": campaign_id, "seed": seed}
    )
    random.Random(int(digest[:16], 16)).shuffle(order)
    return order


def _contract_with_budgets(contract: WorkloadContract, *, proposal_budget: int, execution_budget: int):
    return contract.model_copy(
        update={"proposal_budget": proposal_budget, "trusted_execution_budget": execution_budget}
    )


def _response_with_lifecycle(
    raw_response: str,
    initial_guess: str,
    setup_operation: str,
    *,
    krylov_recycle_dimension: int = 0,
) -> str:
    parsed = parse_formal_proposal(raw_response)
    if parsed.status != "parsed" or parsed.proposal is None or parsed.proposal.kind != "action":
        raise ValueError("fixed_action_response must contain one valid formal action")
    payload = parsed.proposal.model_dump(mode="json")
    payload["lifecycle"] = {
        **payload["lifecycle"],
        "initial_guess": initial_guess,
        "setup_operation": setup_operation,
        "krylov_recycle_dimension": krylov_recycle_dimension,
    }
    return json.dumps(payload, sort_keys=True)


def _response_with_native_batch(
    raw_response: str,
    *,
    rhs_per_setup: int,
    native_rhs_block_size: int,
) -> str:
    parsed = parse_formal_proposal(raw_response)
    if parsed.status != "parsed" or parsed.proposal is None or parsed.proposal.kind != "action":
        raise ValueError("fixed_action_response must contain one valid formal action")
    proposal = parsed.proposal
    if (
        proposal.action is None
        or proposal.lifecycle is None
        or getattr(proposal.action, "execution_platform", None) != NATIVE_EXECUTION_PLATFORM
    ):
        raise ValueError("native batch control requires an AutoPCG native fixed action")
    payload = proposal.model_dump(mode="json")
    payload["lifecycle"] = {
        **payload["lifecycle"],
        "setup_operation": "build",
        "rhs_per_setup": rhs_per_setup,
        "native_rhs_block_size": native_rhs_block_size,
    }
    return json.dumps(payload, sort_keys=True)


def _native_response_backend(raw_response: str) -> str:
    parsed = parse_formal_proposal(raw_response)
    if (
        parsed.status != "parsed"
        or parsed.proposal is None
        or parsed.proposal.action is None
        or getattr(parsed.proposal.action, "execution_platform", None)
        != NATIVE_EXECUTION_PLATFORM
    ):
        raise ValueError("native batch control requires an AutoPCG native fixed action")
    return str(parsed.proposal.action.backend)


def _summaries(
    research_question: str,
    workload_id: str,
    arm_results,
    *,
    arm_design: dict[str, tuple[int, int, str]] | None = None,
):
    summaries = []
    for arm_id, isolated_rows in arm_results.items():
        proposal_budget, execution_budget, budget_class = (arm_design or {}).get(
            arm_id, (None, None, "unspecified")
        )
        runs = [row.result.run for row in isolated_rows if row.result is not None]
        execution_times = [
            execution.preprocess_time_sec
            + execution.setup_time_sec
            + execution.solve_time_sec
            + execution.verify_time_sec
            for run in runs
            for execution in run.executions
            if execution.accepted
        ]
        summaries.append(
            FormalArmSummary(
                arm_id=arm_id,
                research_question=research_question,
                workload_id=workload_id,
                declared_proposal_budget=proposal_budget,
                declared_trusted_execution_budget=execution_budget,
                comparison_budget_class=budget_class,
                run_count=len(isolated_rows),
                applicable_run_count=sum(
                    int(row.result is None or row.result.run.terminal_outcome != "not_applicable")
                    for row in isolated_rows
                ),
                not_applicable_run_count=sum(
                    int(
                        row.result is not None
                        and row.result.run.terminal_outcome == "not_applicable"
                    )
                    for row in isolated_rows
                ),
                satisfied_run_count=sum(int(row.result is not None and row.result.satisfied) for row in isolated_rows),
                proposal_count=sum(len(run.proposals) for run in runs),
                trusted_execution_count=sum(len(run.executions) for run in runs),
                provider_failure_count=sum(
                    int(proposal.terminal_outcome == "provider_failed") for run in runs for proposal in run.proposals
                ),
                total_provider_tokens=sum(
                    proposal.input_tokens + proposal.output_tokens for run in runs for proposal in run.proposals
                ),
                total_provider_cost_usd=sum(
                    proposal.provider_cost_usd for run in runs for proposal in run.proposals
                ),
                unknown_provider_cost_count=sum(
                    int(not proposal.provider_cost_known) for run in runs for proposal in run.proposals
                ),
                total_time_to_first_verified_solution_sec=(
                    sum(
                        run.physical_cost.time_to_first_verified_solution_sec
                        for run in runs
                        if run.physical_cost.time_to_first_verified_solution_sec is not None
                    )
                    if any(run.physical_cost.time_to_first_verified_solution_sec is not None for run in runs)
                    else None
                ),
                total_workload_wall_time_sec=sum(run.physical_cost.workload_wall_time_sec for run in runs),
                best_verified_execution_time_sec=min(execution_times) if execution_times else None,
            )
        )
    return summaries

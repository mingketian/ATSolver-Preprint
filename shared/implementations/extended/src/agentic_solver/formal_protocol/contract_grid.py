"""Expand a draft campaign over a reviewable tolerance/resource contract grid."""

from __future__ import annotations

from typing import Any

from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalArtifactBindings, FormalCampaignPlan


_INCUMBENT_MARGIN_POLICIES = {"disabled_zero", "calibrated"}


def verify_calibration_candidate(payload: dict[str, Any]) -> bool:
    expected = payload.get("candidate_sha256")
    if not isinstance(expected, str):
        return False
    canonical = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    return canonical_sha256(canonical) == expected


def expand_plan_over_contract_grid(
    *, plan: FormalCampaignPlan, calibration: dict[str, Any]
) -> FormalCampaignPlan:
    if plan.status != "draft":
        raise ValueError("only a draft plan may be expanded over a contract grid")
    if calibration.get("status") != "ready_for_review" or not verify_calibration_candidate(calibration):
        raise ValueError("contract calibration candidate is not reviewable or hash-valid")
    margin_policy = plan.evaluation_panel.get("incumbent_noise_margin_policy")
    if margin_policy not in _INCUMBENT_MARGIN_POLICIES:
        raise ValueError(
            "evaluation plan must explicitly set incumbent_noise_margin_policy to "
            "'disabled_zero' or 'calibrated'"
        )
    incumbent_margin = dict(calibration.get("incumbent_replacement_margin") or {})
    if margin_policy == "calibrated" and incumbent_margin.get("status") != "candidate":
        raise ValueError("contract calibration lacks a reviewable incumbent replacement margin")
    effective_absolute_margin = (
        float(incumbent_margin.get("absolute_improvement_sec") or 0.0)
        if margin_policy == "calibrated"
        else 0.0
    )
    effective_relative_margin = (
        float(incumbent_margin.get("relative_improvement_fraction") or 0.0)
        if margin_policy == "calibrated"
        else 0.0
    )
    overhead = dict(calibration.get("search_overhead_estimates_sec") or {})
    execution_overhead_estimate = overhead.get("next_execution_overhead_p10")
    if execution_overhead_estimate is None:
        # Historical frozen calibrations used the fresh-worker-specific name.
        execution_overhead_estimate = overhead.get("action_worker_startup_p10")
    if overhead.get("provider_latency_p10") is None or execution_overhead_estimate is None:
        raise ValueError("contract calibration lacks reviewable provider/execution overhead estimates")
    tolerances = [float(value) for value in calibration.get("target_tolerances", [])]
    conditions = list(calibration.get("recommended_resource_conditions", []))
    if len(set(tolerances)) < 2:
        raise ValueError("contract grid requires at least two target tolerances")
    if len(conditions) < 2:
        raise ValueError("contract grid requires at least two resource conditions")
    requested_sensitivity = set(plan.evaluation_panel.get("contract_sensitivity_workload_ids", []))
    eligible_sensitivity = {
        item.workload.workload_id
        for item in plan.workloads
        if item.workload.contract.regime == "S" and "RQ1" in item.research_questions
    }
    # Resource/tolerance sensitivity is an evaluation estimand. The disjoint
    # experience-corpus campaign only needs the canonical relaxed contract and
    # must not spend provider calls constructing six redundant copies per card.
    sensitivity_ids = (
        requested_sensitivity or eligible_sensitivity
        if plan.purpose == "formal_evaluation"
        else set()
    )
    unknown = sorted(sensitivity_ids - eligible_sensitivity)
    if unknown:
        raise ValueError(f"contract sensitivity workloads are not eligible RQ1/S workloads: {unknown}")
    canonical_tolerance = min(tolerances)
    canonical_condition = next(
        (item for item in conditions if str(item.get("condition_id")) == "relaxed"),
        conditions[0],
    )
    provider_overhead_estimate = overhead.get("provider_latency_p10")
    enable_estimated_stopping = (
        provider_overhead_estimate is not None and execution_overhead_estimate is not None
    )
    preserve_source_contracts = bool(
        plan.evaluation_panel.get("preserve_source_contracts_outside_canonical_ids")
    )
    canonical_contract_ids = set(
        plan.evaluation_panel.get("canonical_contract_workload_ids", [])
    )
    if preserve_source_contracts and not canonical_contract_ids:
        raise ValueError(
            "source-contract preservation requires canonical_contract_workload_ids"
        )
    memory_scope = str(calibration.get("memory_contract_scope") or "process_peak_rss")
    time_scope = str(calibration.get("time_contract_scope") or "fresh_action_worker_wall")
    expanded = []
    for workload_plan in plan.workloads:
        base_id = workload_plan.workload.workload_id
        apply_canonical_contract = (
            not preserve_source_contracts or base_id in canonical_contract_ids
        )
        canonical_contract = workload_plan.workload.contract
        if apply_canonical_contract:
            canonical_contract = canonical_contract.model_copy(
                update={
                    "target_tolerance": canonical_tolerance,
                    "peak_memory_bytes": int(canonical_condition["peak_memory_bytes"]),
                    "per_action_timeout_sec": float(canonical_condition["per_action_timeout_sec"]),
                    "memory_contract_scope": memory_scope,
                    "time_contract_scope": time_scope,
                    "search_stopping_rule": (
                        "estimated_amortized_cost" if enable_estimated_stopping else "fixed_horizon"
                    ),
                    "next_provider_overhead_estimate_sec": float(provider_overhead_estimate or 0.0),
                    "next_execution_overhead_estimate_sec": float(execution_overhead_estimate or 0.0),
                    "incumbent_min_absolute_improvement_sec": effective_absolute_margin,
                    "incumbent_min_relative_improvement": effective_relative_margin,
                }
            )
        canonical_workload = workload_plan.workload.model_copy(update={"contract": canonical_contract})
        expanded.append(workload_plan.model_copy(update={"workload": canonical_workload}))
        if base_id not in sensitivity_ids:
            continue
        for tolerance in tolerances:
            for condition in conditions:
                if (
                    tolerance == canonical_tolerance
                    and str(condition["condition_id"]) == str(canonical_condition["condition_id"])
                ):
                    continue
                condition_id = str(condition["condition_id"])
                contract = canonical_contract.model_copy(
                    update={
                        "contract_id": (
                            f"{canonical_contract.contract_id}::tau={tolerance:.0e}::{condition_id}"
                        ),
                        "target_tolerance": tolerance,
                        "peak_memory_bytes": int(condition["peak_memory_bytes"]),
                        "per_action_timeout_sec": float(condition["per_action_timeout_sec"]),
                        "memory_contract_scope": memory_scope,
                        "time_contract_scope": time_scope,
                    }
                )
                workload = canonical_workload.model_copy(
                    update={
                        "workload_id": (
                            f"{base_id}::tau={tolerance:.0e}::{condition_id}"
                        ),
                        "contract": contract,
                    }
                )
                expanded.append(
                    workload_plan.model_copy(
                        update={
                            "workload": workload,
                            "research_questions": ["RQ1"],
                            "fixed_action": None,
                            "placebo_public_result": None,
                            "placebo_source_provenance_sha256": None,
                        }
                    )
                )
    bindings = plan.artifact_bindings
    contract_hash = str(calibration["candidate_sha256"])
    if bindings is not None:
        bindings = bindings.model_copy(update={"contract_grid_sha256": contract_hash})
    return bind_campaign_plan(
        plan.model_copy(
            update={
                "plan_id": f"{plan.plan_id}-contract-grid-candidate",
                "workloads": expanded,
                "evaluation_panel": {
                    **plan.evaluation_panel,
                    "contract_grid_expanded": True,
                    "contract_sensitivity_workload_ids": sorted(sensitivity_ids),
                    "contract_sensitivity_grid_size": len(tolerances) * len(conditions),
                    "canonical_contract": {
                        "target_tolerance": canonical_tolerance,
                        "condition_id": str(canonical_condition["condition_id"]),
                    },
                    "incumbent_noise_margin_policy": margin_policy,
                    "effective_incumbent_noise_margin": {
                        "absolute_improvement_sec": effective_absolute_margin,
                        "relative_improvement_fraction": effective_relative_margin,
                    },
                    "calibrated_incumbent_noise_margin_is_diagnostic_only": (
                        margin_policy == "disabled_zero"
                    ),
                },
                "artifact_bindings": bindings,
                "plan_sha256": None,
            }
        )
    )


def expand_development_binding_plan(
    *, plan: FormalCampaignPlan, calibration: dict[str, Any]
) -> FormalCampaignPlan:
    """Create a disjoint development-only replay of calibrated resource conditions.

    This plan is not a model-quality experiment. It checks whether the proposed
    RAM/time thresholds remain genuinely binding on previously unused
    development workloads. RQ1 uses the mandatory deterministic anchors plus
    scripted one-shot so that direct, seeded-random, and memory-heavy expert
    actions are represented without provider calls. M/Q retain prespecified
    lifecycle actions.
    """
    if plan.status != "draft" or plan.purpose != "development_pilot":
        raise ValueError("binding validation requires a draft development_pilot plan")
    if calibration.get("status") != "ready_for_review" or not verify_calibration_candidate(calibration):
        raise ValueError("contract calibration candidate is not reviewable or hash-valid")
    conditions = list(calibration.get("recommended_resource_conditions", []))
    if {str(row.get("condition_id")) for row in conditions} != {
        "relaxed",
        "ram_constrained",
        "time_constrained",
    }:
        raise ValueError("binding validation requires relaxed, RAM, and time conditions")
    target_tolerance = min(float(value) for value in calibration.get("target_tolerances", []))
    memory_scope = str(calibration.get("memory_contract_scope"))
    time_scope = str(calibration.get("time_contract_scope"))
    expanded = []
    for item in plan.workloads:
        for condition in conditions:
            condition_id = str(condition["condition_id"])
            contract = item.workload.contract.model_copy(
                update={
                    "contract_id": f"{item.workload.contract.contract_id}::binding::{condition_id}",
                    "target_tolerance": target_tolerance,
                    "peak_memory_bytes": int(condition["peak_memory_bytes"]),
                    "per_action_timeout_sec": float(condition["per_action_timeout_sec"]),
                    "memory_contract_scope": memory_scope,
                    "time_contract_scope": time_scope,
                    "search_stopping_rule": "fixed_horizon",
                    "next_provider_overhead_estimate_sec": 0.0,
                    "next_execution_overhead_estimate_sec": 0.0,
                    "incumbent_min_absolute_improvement_sec": 0.0,
                    "incumbent_min_relative_improvement": 0.0,
                }
            )
            workload = item.workload.model_copy(
                update={
                    "workload_id": f"{item.workload.workload_id}::binding::{condition_id}",
                    "contract": contract,
                }
            )
            expanded.append(item.model_copy(update={"workload": workload}))
    bindings = plan.artifact_bindings
    if bindings is not None:
        bindings = bindings.model_copy(
            update={"contract_grid_sha256": str(calibration["candidate_sha256"])}
        )
    return bind_campaign_plan(
        plan.model_copy(
            update={
                "plan_id": f"{plan.plan_id}-contract-binding-validation",
                "workloads": expanded,
                "rq1_arms": [
                    "package_default",
                    "one_shot",
                    "fixed_gmres_no_pc",
                    "expert_rules",
                    "random_legal_search",
                ],
                "evaluation_panel": {
                    **plan.evaluation_panel,
                    "contract_binding_validation": True,
                    "calibration_candidate_sha256": calibration["candidate_sha256"],
                    "condition_ids": [str(row["condition_id"]) for row in conditions],
                    "claim_eligible": False,
                },
                "analysis_revision": "development-only-independent-contract-binding-validation",
                "artifact_bindings": bindings,
                "plan_sha256": None,
            }
        )
    )


def attach_artifact_bindings(
    *, plan: FormalCampaignPlan, binding_hashes: dict[str, str]
) -> FormalCampaignPlan:
    bindings = FormalArtifactBindings.model_validate(binding_hashes)
    return bind_campaign_plan(plan.model_copy(update={"artifact_bindings": bindings, "plan_sha256": None}))

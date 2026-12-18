"""Cross-artifact validation and sealing for the executable formal campaign plan."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.artifact_binding import verify_sealed_artifact
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    advisor_plan_split,
    is_advisor_population,
)
from agentic_solver.formal_protocol.campaign_plan import audit_frozen_campaign_plan, bind_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.frozen_memory import load_frozen_corpus
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.placebo_bank import (
    FrozenPlaceboBank,
    placebo_candidates_for_workload,
    verify_placebo_bank,
)
from agentic_solver.formal_protocol.protocol_artifacts import (
    build_plan_action_registry,
    build_plan_arm_assignments,
    build_provider_protocol,
    build_trusted_runtime_protocol,
    expected_plan_arm_keys,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    load_frozen_rq3_m_control_bundle,
)
from agentic_solver.formal_protocol.schemas import FormalArtifactBindings, FormalCampaignPlan


CORE_ARTIFACT_KEYS = {
    "population_manifest_sha256": "population_manifest",
    "contract_grid_sha256": "contract_grid",
    "action_registry_sha256": "action_registry",
    "verifier_protocol_sha256": "verifier_protocol",
    "arm_assignments_sha256": "arm_assignments",
    "lifecycle_protocol_sha256": "lifecycle_protocol",
    "analysis_plan_sha256": "analysis_plan",
    "cost_upper_bound_sha256": "cost_upper_bound",
    "approval_record_sha256": "approval_record",
}


def seal_campaign_plan(
    *,
    plan: FormalCampaignPlan,
    artifacts: dict[str, dict[str, Any]],
    output_path: Path,
    rq4_corpus_path: Path | None = None,
    f2_placebo_bank_path: Path | None = None,
    rq3_m_control_bundle_path: Path | None = None,
) -> FormalCampaignPlan:
    if plan.status != "draft":
        raise ValueError("only a draft campaign plan may be sealed")
    missing = sorted(set(CORE_ARTIFACT_KEYS.values()) - set(artifacts))
    if missing:
        raise ValueError(f"missing core frozen artifacts: {missing}")
    for name, payload in artifacts.items():
        if payload.get("status") != "frozen" or not verify_sealed_artifact(payload):
            raise ValueError(f"artifact is not sealed and frozen: {name}")
    violations = validate_plan_consistency(plan=plan, artifacts=artifacts)
    questions = {rq for workload in plan.workloads for rq in workload.research_questions}
    rq4_hash = None
    retrieval_required = (
        "RQ4" in questions
        or plan.evaluation_panel.get("comparison_protocol")
        == "c4_retrieval_channels_v1"
    )
    if retrieval_required:
        if rq4_corpus_path is None:
            violations.append("retrieval_corpus_missing")
        else:
            corpus = load_frozen_corpus(rq4_corpus_path)
            rq4_hash = corpus.corpus_sha256
    f2_hash = None
    if "RQ2_F2" in questions:
        if f2_placebo_bank_path is None:
            violations.append("f2_placebo_bank_missing")
        else:
            bank = FrozenPlaceboBank.model_validate_json(
                f2_placebo_bank_path.read_text(encoding="utf-8")
            )
            if not verify_placebo_bank(bank):
                violations.append("f2_placebo_bank_hash_mismatch")
            else:
                f2_hash = bank.bank_sha256
                for index, workload in enumerate(plan.workloads):
                    if "RQ2_F2" not in workload.research_questions:
                        continue
                    if not placebo_candidates_for_workload(
                        bank=bank,
                        workload=workload.workload,
                    ):
                        violations.append(
                            f"workload_{index}:f2_placebo_stratum_not_in_bound_bank"
                        )
    rq3_m_control_hash = None
    active_m = set(
        dict(plan.evaluation_panel.get("active_agent_arms") or {}).get("RQ3_M")
        or []
    )
    if active_m & {
        "frozen_expert_break_even",
        "supervised_ranker",
        "model_based_search",
    }:
        if rq3_m_control_bundle_path is None:
            violations.append("rq3_m_control_bundle_missing")
        else:
            rq3_m_control_hash = load_frozen_rq3_m_control_bundle(
                rq3_m_control_bundle_path
            ).artifact_sha256
    if violations:
        raise ValueError("campaign plan consistency failed: " + ";".join(violations))
    bindings_payload = {
        key: str(artifacts[name]["artifact_sha256"])
        for key, name in CORE_ARTIFACT_KEYS.items()
    }
    bindings = FormalArtifactBindings(
        **bindings_payload,
        rq4_corpus_sha256=rq4_hash,
        f2_placebo_bank_sha256=f2_hash,
        rq3_m_control_bundle_sha256=rq3_m_control_hash,
    )
    retrieval_path = plan.retrieval_corpus_path
    if rq4_corpus_path is not None:
        try:
            retrieval_path = str(rq4_corpus_path.resolve().relative_to(output_path.parent.resolve()))
        except ValueError:
            retrieval_path = str(rq4_corpus_path.resolve())
    placebo_bank_path = plan.f2_placebo_bank_path
    if f2_placebo_bank_path is not None:
        try:
            placebo_bank_path = str(
                f2_placebo_bank_path.resolve().relative_to(output_path.parent.resolve())
            )
        except ValueError:
            placebo_bank_path = str(f2_placebo_bank_path.resolve())
    rq3_control_path = plan.rq3_m_control_bundle_path
    if rq3_m_control_bundle_path is not None:
        try:
            rq3_control_path = str(
                rq3_m_control_bundle_path.resolve().relative_to(
                    output_path.parent.resolve()
                )
            )
        except ValueError:
            rq3_control_path = str(rq3_m_control_bundle_path.resolve())
    sealed = bind_campaign_plan(
        plan.model_copy(
            update={
                "status": "frozen",
                "artifact_bindings": bindings,
                "retrieval_corpus_path": retrieval_path,
                "f2_placebo_bank_path": placebo_bank_path,
                "rq3_m_control_bundle_path": rq3_control_path,
                "plan_sha256": None,
            }
        )
    )
    blockers = audit_frozen_campaign_plan(sealed, plan_path=output_path)
    if blockers:
        raise ValueError("sealed campaign preflight failed: " + ";".join(blockers))
    return sealed


def validate_plan_consistency(
    *, plan: FormalCampaignPlan, artifacts: dict[str, dict[str, Any]]
) -> list[str]:
    violations: list[str] = []
    violations.extend(_governance_violations(plan=plan, artifacts=artifacts))
    population = artifacts["population_manifest"]
    advisor_population = is_advisor_population(population)
    population_rows = (
        {
            advisor_family_sha256(row): row
            for row in population.get("rows", [])
        }
        if advisor_population
        else {
            str(row["benchmark_spec_sha256"]): row
            for row in population.get("rows", [])
        }
    )
    expected_split = {
        "development_pilot": str(
            plan.evaluation_panel.get("source_split") or "development"
        ),
        "experience_corpus_build": "experience_corpus",
        "formal_evaluation": "formal_evaluation",
    }[plan.purpose]
    grid = artifacts["contract_grid"]
    shared_grid = grid.get("shared") if isinstance(grid.get("shared"), dict) else {}
    tolerances = {
        float(value)
        for value in (grid.get("target_tolerances") or shared_grid.get("target_tolerances") or [])
    }
    coverage_thresholds = {
        float(value)
        for value in (
            grid.get("coverage_thresholds") or shared_grid.get("coverage_thresholds") or []
        )
    }
    proposal_budgets = {
        int(value)
        for value in (grid.get("proposal_budgets") or shared_grid.get("proposal_budgets") or [])
    }
    execution_budgets = {
        int(value)
        for value in (
            grid.get("trusted_execution_budgets")
            or shared_grid.get("trusted_execution_budgets")
            or []
        )
    }
    allowed_shapes = _contract_grid_shapes(grid)
    conditions = {
        (int(item["peak_memory_bytes"]), float(item["per_action_timeout_sec"]))
        for item in grid.get("recommended_resource_conditions", [])
    }
    expected_grid = {(tolerance, condition) for tolerance in tolerances for condition in conditions}
    observed_grid_by_workload: dict[str, set[tuple[float, tuple[int, float]]]] = {}
    registry = artifacts["action_registry"]
    solvers = set(registry.get("solvers", []))
    preconditioners = set(registry.get("preconditioners", []))
    backends = set(registry.get("backends", []))
    native_plan = {
        item.workload.contract.execution_platform for item in plan.workloads
    } == {"autopcg_native_v1"}
    plan_bound_artifacts = (
        registry.get("schema_version")
        == "atsolver-plan-bound-native-action-registry-v1"
    )
    if native_plan and not plan_bound_artifacts:
        violations.append("native_plan_requires_plan_bound_action_registry")
    if plan_bound_artifacts:
        expected_registry = build_plan_action_registry(plan)
        if registry.get("execution_platform") != "autopcg_native_v1":
            violations.append("native_action_registry_platform_mismatch")
        observed_registry = {
            key: registry.get(key) for key in expected_registry
        }
        if observed_registry != expected_registry:
            violations.append("native_action_registry_semantics_mismatch")
        if registry.get("action_authority_sha256") != expected_registry.get(
            "action_authority_sha256"
        ):
            violations.append("native_action_authority_mismatch")
    for index, workload_plan in enumerate(plan.workloads):
        for provenance in workload_plan.workload.provenance_sha256s:
            row = population_rows.get(provenance)
            if row is None:
                violations.append(f"workload_{index}:population_provenance_missing")
            elif (
                advisor_plan_split(row, purpose=plan.purpose)
                if advisor_population
                else row.get("split")
            ) != expected_split:
                violations.append(f"workload_{index}:population_split_mismatch")
        contract = workload_plan.workload.contract
        if allowed_shapes and (
            contract.regime,
            int(contract.system_count),
            int(contract.rhs_count),
        ) not in allowed_shapes:
            violations.append(f"workload_{index}:workload_shape_not_in_grid")
        if tolerances and float(contract.target_tolerance) not in tolerances:
            violations.append(f"workload_{index}:tolerance_not_in_grid")
        if coverage_thresholds and float(contract.coverage_threshold) not in coverage_thresholds:
            violations.append(f"workload_{index}:coverage_threshold_not_in_grid")
        if proposal_budgets and int(contract.proposal_budget) not in proposal_budgets:
            violations.append(f"workload_{index}:proposal_budget_not_in_grid")
        if execution_budgets and int(contract.trusted_execution_budget) not in execution_budgets:
            violations.append(f"workload_{index}:execution_budget_not_in_grid")
        resource_pair = (int(contract.peak_memory_bytes or 0), float(contract.per_action_timeout_sec or 0.0))
        if conditions and resource_pair not in conditions:
            violations.append(f"workload_{index}:resource_contract_not_in_grid")
        base_workload_id = workload_plan.workload.workload_id.split("::tau=", 1)[0]
        observed_grid_by_workload.setdefault(base_workload_id, set()).add(
            (float(contract.target_tolerance), resource_pair)
        )
        if not set(contract.admissible_solvers) <= solvers:
            violations.append(f"workload_{index}:solver_outside_registry")
        if not set(contract.admissible_preconditioners) <= preconditioners:
            violations.append(f"workload_{index}:preconditioner_outside_registry")
        if not set(contract.available_backends) <= backends:
            violations.append(f"workload_{index}:backend_outside_registry")
    if plan.purpose == "formal_evaluation" and plan.evaluation_panel.get(
        "include_all_external"
    ):
        expected_external = {
            provenance
            for provenance, row in population_rows.items()
            if row.get("split") == "formal_evaluation"
            and row.get("source_kind") in {"suite_sparse", "application"}
        }
        observed_s = {
            provenance
            for workload_plan in plan.workloads
            if workload_plan.workload.contract.regime == "S"
            for provenance in workload_plan.workload.provenance_sha256s
        }
        missing_external = expected_external - observed_s
        if missing_external:
            violations.append(
                f"evaluation_panel_external_incomplete:{len(missing_external)}"
            )
        declared_external = plan.evaluation_panel.get("external_s_workload_count")
        if declared_external is not None and int(declared_external) != len(expected_external):
            violations.append("evaluation_panel_external_count_mismatch")
        generated_limit = plan.evaluation_panel.get("generated_s_workload_limit")
        declared_generated = plan.evaluation_panel.get("generated_s_workload_count")
        observed_generated = {
            provenance
            for provenance in observed_s
            if population_rows.get(provenance, {}).get("source_kind") == "generated"
        }
        if generated_limit is not None and len(observed_generated) > int(generated_limit):
            violations.append("evaluation_panel_generated_limit_exceeded")
        if declared_generated is not None and int(declared_generated) != len(observed_generated):
            violations.append("evaluation_panel_generated_count_mismatch")
    contract_grid_expanded = (
        plan.evaluation_panel.get("contract_grid_expanded") is True
    )
    if plan.purpose == "formal_evaluation" and expected_grid and contract_grid_expanded:
        declared_sensitivity_ids = plan.evaluation_panel.get(
            "contract_sensitivity_workload_ids"
        )
        sensitivity_ids = (
            set(observed_grid_by_workload)
            if declared_sensitivity_ids is None
            and contract_grid_expanded
            else set(declared_sensitivity_ids or [])
        )
        unknown_sensitivity = sensitivity_ids - set(observed_grid_by_workload)
        if unknown_sensitivity:
            violations.append(f"contract_sensitivity_workloads_missing:{len(unknown_sensitivity)}")
        for base_workload_id in sorted(sensitivity_ids & set(observed_grid_by_workload)):
            observed_grid = observed_grid_by_workload[base_workload_id]
            if observed_grid != expected_grid:
                violations.append(f"contract_grid_incomplete:{base_workload_id}")
    assignments = artifacts["arm_assignments"]
    assignment_rows = list(assignments.get("arms", []))
    model_ids = {arm.get("model_id") for arm in assignment_rows if arm.get("model_id")}
    seeds = {int(arm["seed"]) for arm in assignment_rows if "seed" in arm}
    if not plan_bound_artifacts and model_ids != {plan.provider.model_id}:
        violations.append("provider_model_mismatch_with_arm_assignments")
    if not set(plan.seeds) <= seeds:
        violations.append("plan_seed_missing_from_arm_assignments")
    questions = {rq for item in plan.workloads for rq in item.research_questions}
    if plan_bound_artifacts:
        lifecycle = artifacts.get("lifecycle_protocol") or {}
        trusted_runtime = lifecycle.get("trusted_runtime") or {}
        expected_runtime = build_trusted_runtime_protocol(plan)
        runtime_hash = trusted_runtime.get("trusted_runtime_sha256")
        if trusted_runtime != expected_runtime:
            violations.append("trusted_runtime_protocol_mismatch")
        action_hash = registry.get("action_authority_sha256")
        expected_assignments = build_plan_arm_assignments(
            plan,
            action_authority_sha256=str(action_hash or ""),
            trusted_runtime_sha256=str(runtime_hash or ""),
        )
        observed_keys = {
            (
                str(row.get("research_question")),
                str(row.get("arm_id")),
                int(row.get("seed", -1)),
            )
            for row in assignment_rows
        }
        expected_keys = expected_plan_arm_keys(plan)
        if observed_keys != expected_keys:
            violations.append("arm_assignments_not_exact_for_plan")
        if canonical_sha256(assignment_rows) != canonical_sha256(
            expected_assignments["arms"]
        ):
            violations.append("arm_assignment_semantics_mismatch")
        if assignments.get("provider_protocol") != build_provider_protocol(plan):
            violations.append("provider_protocol_mismatch")
        if assignments.get("action_authority_sha256") != action_hash:
            violations.append("arm_action_authority_mismatch")
        if assignments.get("trusted_runtime_sha256") != runtime_hash:
            violations.append("arm_trusted_runtime_mismatch")
    active_mapping = dict(plan.evaluation_panel.get("active_agent_arms") or {})
    rq3_m_expected = set(
        active_mapping.get("RQ3_M")
        or {
            "rebuild_every_rhs",
            "library_default_reuse",
            "validated_setup_reuse",
            "lifecycle_aware",
        }
    )
    rq3_q_expected = set(
        active_mapping.get("RQ3_Q")
        or {
            "cold_static",
            "warm_start",
            "policy_carryover",
            "carryover_prespecified_rebuild",
        }
    )
    expected_controllers = {
        "RQ1": {
            "structured_free_parent_sequential"
            if item == "structured_free_parent"
            else "scalar_feedback_sequential"
            if item == "scalar_sequential"
            else item
            for item in plan.rq1_arms
        },
        "RQ3_M": rq3_m_expected,
        "RQ3_Q": rq3_q_expected,
    }
    # Plan-bound artifacts have already been checked for exact keys and exact
    # row semantics above.  The controller-completeness rules below predate
    # contribution aliases (C2/C3/C4), so retain them only for legacy bundles.
    legacy_assignment_seeds = [] if plan_bound_artifacts else plan.seeds
    for seed in legacy_assignment_seeds:
        rows_for_seed = [row for row in assignment_rows if int(row.get("seed", -1)) == seed]
        for rq, required in expected_controllers.items():
            if rq not in questions:
                continue
            observed = {str(row.get("controller")) for row in rows_for_seed if row.get("research_question") == rq}
            if not required <= observed:
                violations.append(f"arm_assignments_incomplete:{rq}:seed{seed}")
        if "RQ2_F2" in questions:
            observed_feedback = {
                str(row.get("feedback_arm"))
                for row in rows_for_seed
                if row.get("research_question") == "RQ2_F2"
            }
            if not {"none", "scalar", "structured", "placebo_structured"} <= observed_feedback:
                violations.append(f"arm_assignments_incomplete:RQ2_F2:seed{seed}")
        if "RQ4" in questions:
            observed_retrieval = {
                str(row.get("retrieval_condition"))
                for row in rows_for_seed
                if row.get("research_question") == "RQ4"
            }
            if not {"off", "compatible"} <= observed_retrieval:
                violations.append(f"arm_assignments_incomplete:RQ4:seed{seed}")
    verifier = artifacts["verifier_protocol"]
    if verifier.get("tolerance_multiplier", 1.0) != 1.0 or not verifier.get(
        "original_system_validation"
    ):
        violations.append("verifier_not_exact_original_system")
    return violations


def _governance_violations(
    *, plan: FormalCampaignPlan, artifacts: dict[str, dict[str, Any]]
) -> list[str]:
    """Require one reviewed cost bound and approval over the exact plan scope."""

    violations: list[str] = []
    cost = artifacts.get("cost_upper_bound") or {}
    approval = artifacts.get("approval_record") or {}
    if cost.get("plan_sha256") != plan.plan_sha256:
        violations.append("cost_upper_bound_plan_mismatch")
    if cost.get("protocol_sha256") != plan.protocol_sha256:
        violations.append("cost_upper_bound_protocol_mismatch")
    if cost.get("assigned_upper_bounds") != estimate_campaign_cost(plan).get(
        "assigned_upper_bounds"
    ):
        violations.append("cost_upper_bound_assigned_work_mismatch")
    provider_cost_upper_bound = cost.get("provider_cost_upper_bound_usd")
    if not isinstance(provider_cost_upper_bound, (int, float)) or float(
        provider_cost_upper_bound
    ) < 0.0:
        violations.append("cost_upper_bound_usd_invalid")
    if approval.get("decision") != "approved":
        violations.append("formal_approval_missing")
    if approval.get("approved_plan_sha256") != plan.plan_sha256:
        violations.append("approval_plan_mismatch")
    if approval.get("approved_protocol_sha256") != plan.protocol_sha256:
        violations.append("approval_protocol_mismatch")
    if approval.get("approved_cost_candidate_sha256") != cost.get(
        "source_candidate_sha256"
    ):
        violations.append("approval_cost_bound_mismatch")
    approval_source = approval.get("source_candidate_sha256")
    for name, artifact in artifacts.items():
        governance = artifact.get("governance") or {}
        if governance.get("approval_record_candidate_sha256") != approval_source:
            violations.append(f"artifact_approval_scope_mismatch:{name}")
    return violations


def _contract_grid_shapes(grid: dict[str, Any]) -> set[tuple[str, int, int]]:
    """Expand the declared S/M/Q shape grid into exact admissible triples."""

    shapes: set[tuple[str, int, int]] = set()
    for item in grid.get("contracts", []):
        if not isinstance(item, dict):
            continue
        regime = str(item.get("regime") or "")
        raw_system_counts = item.get("system_counts")
        if raw_system_counts is None and item.get("system_count") is not None:
            raw_system_counts = [item["system_count"]]
        raw_rhs_counts = item.get("rhs_counts")
        if raw_rhs_counts is None and item.get("rhs_count") is not None:
            raw_rhs_counts = [item["rhs_count"]]
        if not isinstance(raw_system_counts, list) or not isinstance(raw_rhs_counts, list):
            continue
        for system_count in raw_system_counts:
            for rhs_count in raw_rhs_counts:
                shapes.add((regime, int(system_count), int(rhs_count)))
    return shapes

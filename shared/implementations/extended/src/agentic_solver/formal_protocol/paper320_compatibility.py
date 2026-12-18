"""Adapt the imported Paper320 labels to the current executable S/M/Q runtime."""

from __future__ import annotations

from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.benchmark.paper320 import (
    audit_paper320_manifest,
    list_paper320_workload_contract_suite,
    load_paper320_manifest,
)
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan, verify_campaign_plan
from agentic_solver.formal_protocol.arm_selection import (
    LEGACY_COMPATIBILITY_RQ1_ARMS,
    LEGACY_COMPATIBILITY_RQ3_M_ARMS,
    LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import _materialize_row
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalCampaignPlan,
    FormalLifecycleIntent,
    FormalWorkload,
    FormalWorkloadPlan,
    WorkloadContract,
)
from agentic_solver.schemas import SolverActionSpec


PAPER320_M_RHS_COUNTS = {
    "m1_rhs4_batch": 4,
    "m2_rhs8_batch": 8,
    "m3_rhs16_amortized": 16,
    "m4_rhs8_memory_tight": 8,
}
PAPER320_Q_SEQUENCE_LENGTH = 6


def build_paper320_compatibility_plan(
    *,
    base_plan: FormalCampaignPlan,
    manifest_path: Path | None = None,
) -> tuple[FormalCampaignPlan, dict[str, Any]]:
    """Build a separate 320-label panel without changing the main estimand."""

    source = load_paper320_manifest(manifest_path)
    source_audit = audit_paper320_manifest(manifest_path)
    if source_audit["status"] != "pass":
        raise ValueError("Paper320 source audit failed: " + "; ".join(source_audit["blockers"]))
    rows = {str(row["case_id"]): row for row in source["cases"]}
    specs = {
        spec.case_id: spec
        for spec in list_paper320_workload_contract_suite(manifest_path)
    }
    workloads: list[FormalWorkloadPlan] = []
    for case_id in [str(row["case_id"]) for row in source["cases"]]:
        row = rows[case_id]
        spec = specs[case_id]
        block = str(row["metadata"]["source"])
        if block in {
            "paper320:S_synthetic_single_matrix",
            "paper320:S_public_matrix",
            "paper320:R_recovery_stress",
        }:
            workloads.append(_single_system_plan(spec, row))
        elif block == "paper320:M_multi_rhs":
            workloads.append(_multi_rhs_plan(spec, row))
        elif block == "paper320:Q_sequence":
            workloads.append(_sequence_plan(spec, row))
        else:
            raise ValueError(f"unsupported Paper320 block {block!r}")

    plan = bind_campaign_plan(
        FormalCampaignPlan(
            plan_id="paper320-current-runtime-compatibility-candidate",
            status="draft",
            purpose="formal_evaluation",
            protocol_sha256=base_plan.protocol_sha256,
            provider=base_plan.provider,
            workloads=workloads,
            horizon=4,
            rq1_arms=LEGACY_COMPATIBILITY_RQ1_ARMS,
            seeds=list(base_plan.seeds),
            epsilon_b=base_plan.epsilon_b,
            worker_timeout_sec=max(base_plan.worker_timeout_sec, 240.0),
            bootstrap_samples=base_plan.bootstrap_samples,
            analysis_seed=base_plan.analysis_seed,
            failure_penalty_sec=base_plan.failure_penalty_sec,
            retiming_repeats=None,
            analysis_revision="paper320-current-runtime-compatibility-analysis-v1",
            evaluation_panel={
                "panel_id": "paper320_compatibility",
                "active_agent_arms": {
                    "RQ3_M": LEGACY_COMPATIBILITY_RQ3_M_ARMS,
                    "RQ3_Q": LEGACY_COMPATIBILITY_RQ3_Q_ARMS,
                },
                "evidence_tier": "secondary_compatibility",
                "claim_eligibility": "secondary_only_never_confirmatory",
                "appendix_only": True,
                "main_protocol_modified": False,
                "selection_timing": (
                    "before every compatibility provider or solver execution"
                ),
                "result_pooling_rule": "never_pool_compatibility_with_primary",
                "evidence_role": "secondary_compatibility_not_main_confirmatory",
                "incumbent_noise_margin_policy": "disabled_zero",
                "source_suite": source["suite"],
                "source_case_count": source["case_count"],
                "source_manifest_file_sha256": source_audit["source_manifest_file_sha256"],
                "source_manifest_canonical_sha256": source_audit[
                    "source_manifest_canonical_sha256"
                ],
                "source_public_matrix_count": source_audit["public_matrix_count"],
                "adapter": "paper320-labels-to-current-formal-smq-v1",
                "m_rhs_count_mapping": PAPER320_M_RHS_COUNTS,
                "q_sequence_length": PAPER320_Q_SEQUENCE_LENGTH,
                "q_adapter_rule": (
                    "materialize six deterministic related systems per source Q label; "
                    "q1 is gradual parameter drift, q2 has a midpoint regime switch, "
                    "q3 repeats the identical matrix as a same-matrix reuse safety probe"
                ),
                "source_budget_interpretation": (
                    "S/R/M retain the source proposal budget; Q requires one decision per system "
                    "and therefore uses six sequence decisions in current runtime"
                ),
                "pooling_rule": (
                    "never pool with the main confirmatory, external stress, mathematical screening, "
                    "legacy 167, historical, or oracle estimands"
                ),
                "rq2_rq4_rule": (
                    "Paper320 labels are all executed for RQ1/RQ3 compatibility; feedback-payload and "
                    "retrieval causality remain in the disjoint main protocol and are not duplicated here"
                ),
                "deployment_timing_role": "online_selected_candidate_measurement",
            },
        )
    )
    audit = audit_paper320_compatibility_plan(plan=plan, source_manifest=source)
    return plan, audit


def audit_paper320_compatibility_plan(
    *, plan: FormalCampaignPlan, source_manifest: dict[str, Any]
) -> dict[str, Any]:
    source_ids = [str(row["case_id"]) for row in source_manifest["cases"]]
    plan_ids = [item.workload.workload_id for item in plan.workloads]
    regime_counts = Counter(item.workload.contract.regime for item in plan.workloads)
    blockers = []
    if not verify_campaign_plan(plan):
        blockers.append("campaign_plan_hash_invalid")
    if plan_ids != source_ids:
        blockers.append("source_case_order_or_coverage_mismatch")
    if len(plan_ids) != 320 or len(set(plan_ids)) != 320:
        blockers.append("plan_does_not_contain_320_unique_labels")
    if dict(regime_counts) != {"S": 256, "M": 40, "Q": 24}:
        blockers.append(f"regime_counts_mismatch:{dict(regime_counts)}")
    if any(
        item.workload.contract.incumbent_min_absolute_improvement_sec != 0.0
        or item.workload.contract.incumbent_min_relative_improvement != 0.0
        for item in plan.workloads
    ):
        blockers.append("nonzero_incumbent_noise_margin")
    m_items = [item for item in plan.workloads if item.workload.contract.regime == "M"]
    if any(
        item.workload.contract.rhs_count
        != PAPER320_M_RHS_COUNTS[_contract_id(item.workload.workload_id)]
        for item in m_items
    ):
        blockers.append("m_rhs_mapping_mismatch")
    q_items = [item for item in plan.workloads if item.workload.contract.regime == "Q"]
    if any(
        item.workload.contract.system_count != PAPER320_Q_SEQUENCE_LENGTH
        or len(item.workload.case_specs) != PAPER320_Q_SEQUENCE_LENGTH
        for item in q_items
    ):
        blockers.append("q_sequence_adapter_incomplete")
    payload = {
        "schema_version": "atsolver-paper320-compatibility-plan-audit-v1",
        "status": "pass" if not blockers else "fail",
        "blockers": blockers,
        "plan_id": plan.plan_id,
        "plan_sha256": plan.plan_sha256,
        "source_label_count": len(source_ids),
        "plan_label_count": len(plan_ids),
        "regime_counts": dict(sorted(regime_counts.items())),
        "noise_margins_all_zero": not any(
            item.workload.contract.incumbent_min_absolute_improvement_sec
            or item.workload.contract.incumbent_min_relative_improvement
            for item in plan.workloads
        ),
        "m_rhs_count_distribution": dict(
            sorted(Counter(item.workload.contract.rhs_count for item in m_items).items())
        ),
        "q_sequence_count": len(q_items),
        "q_system_count_each": PAPER320_Q_SEQUENCE_LENGTH,
        "separate_estimand": True,
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    return payload


def build_paper320_population_candidate(
    *, plan: FormalCampaignPlan, repo_root: Path
) -> dict[str, Any]:
    """Materialize every adapted matrix spec into a formal-only provenance manifest."""

    specs_by_hash: dict[str, BenchmarkCaseSpec] = {}
    label_memberships: defaultdict[str, list[str]] = defaultdict(list)
    for item in plan.workloads:
        for spec, provenance in zip(
            item.workload.case_specs,
            item.workload.provenance_sha256s,
            strict=True,
        ):
            specs_by_hash.setdefault(provenance, spec)
            label_memberships[provenance].append(item.workload.workload_id)
    rows = []
    for provenance, spec in sorted(specs_by_hash.items()):
        row = _materialize_row(spec=spec, repo_root=repo_root)
        if row["benchmark_spec_sha256"] != provenance:
            raise ValueError(f"Paper320 provenance mismatch for {spec.case_id}")
        row["split"] = "formal_evaluation"
        row["split_group"] = canonical_sha256(
            {
                "paper320_family": row["family_group"],
                "matrix_sha256": row["matrix_sha256"],
            }
        )
        row["paper320_workload_labels"] = sorted(label_memberships[provenance])
        rows.append(row)
    blockers = sorted(
        {
            blocker
            for row in rows
            for blocker in row.get("freeze_blockers", [])
        }
    )
    matrix_groups: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[str(row["matrix_sha256"])].append(str(row["workload_id"]))
    duplicate_groups = [sorted(ids) for ids in matrix_groups.values() if len(ids) > 1]
    payload = {
        "schema_version": "atsolver-paper320-current-runtime-population-v1",
        "status": "ready_for_review" if not blockers else "draft",
        "source_suite": "paper320_workload_contracts",
        "source_label_count": len(plan.workloads),
        "case_count": len(rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": {"formal_evaluation": len(rows)},
        "family_group_count": len({row["family_group"] for row in rows}),
        "split_group_count": len({row["split_group"] for row in rows}),
        "rows": rows,
        "duplicate_matrix_groups": duplicate_groups,
        "split_leakage": [],
        "external_validity_summary": {
            "source_kind_counts": dict(
                sorted(Counter(row["source_kind"] for row in rows).items())
            ),
            "public_suite_sparse_spec_count": sum(
                row["source_kind"] == "suite_sparse" for row in rows
            ),
            "public_suite_sparse_unique_matrix_count": len(
                {
                    row["matrix_sha256"]
                    for row in rows
                    if row["source_kind"] == "suite_sparse"
                }
            ),
            "public_suite_sparse_unique_source_artifact_count": len(
                {
                    row["source_uri"]
                    for row in rows
                    if row["source_kind"] == "suite_sparse"
                }
            ),
            "public_numerical_duplicate_disclosure": (
                "HB/bcsstk06 and HB/bcsstk07 have distinct source artifacts and file "
                "checksums but materialize to the same sparse numerical matrix."
            ),
        },
        "adapter_design": {
            "source_labels": len(plan.workloads),
            "materialized_specs": len(rows),
            "q_labels": sum(item.workload.contract.regime == "Q" for item in plan.workloads),
            "q_systems_per_label": PAPER320_Q_SEQUENCE_LENGTH,
            "note": (
                "The source has 320 workload labels. Q labels expand into six executable "
                "systems, so the provenance manifest contains more rows than labels."
            ),
        },
        "freeze_blockers": blockers,
        "freeze_instruction": (
            "Keep this population bound only to the Paper320 compatibility plan and never "
            "merge its estimand with the main confirmatory population."
        ),
    }
    return {**payload, "candidate_sha256": canonical_sha256(payload)}


def _single_system_plan(spec: BenchmarkCaseSpec, row: dict[str, Any]) -> FormalWorkloadPlan:
    contract = _contract(row, regime="S", system_count=1, rhs_count=1)
    return FormalWorkloadPlan(
        workload=FormalWorkload(
            workload_id=spec.case_id,
            contract=contract,
            case_specs=[spec],
            rhs_seeds=[0],
            provenance_sha256s=[canonical_sha256(spec.model_dump(mode="json"))],
        ),
        research_questions=["RQ1"],
        fixed_action=_fixed_action(row, setup_operation="build"),
    )


def _multi_rhs_plan(spec: BenchmarkCaseSpec, row: dict[str, Any]) -> FormalWorkloadPlan:
    rhs_count = PAPER320_M_RHS_COUNTS[str(row["contract_id"])]
    contract = _contract(row, regime="M", system_count=1, rhs_count=rhs_count)
    return FormalWorkloadPlan(
        workload=FormalWorkload(
            workload_id=spec.case_id,
            contract=contract,
            case_specs=[spec],
            rhs_seeds=list(range(rhs_count)),
            provenance_sha256s=[canonical_sha256(spec.model_dump(mode="json"))],
        ),
        research_questions=["RQ3_M"],
        fixed_action=_fixed_action(row, setup_operation="reuse_same_matrix"),
    )


def _sequence_plan(spec: BenchmarkCaseSpec, row: dict[str, Any]) -> FormalWorkloadPlan:
    members = _sequence_members(spec, str(row["contract_id"]))
    contract = _contract(
        row,
        regime="Q",
        system_count=PAPER320_Q_SEQUENCE_LENGTH,
        rhs_count=1,
    ).model_copy(
        update={
            "proposal_budget": PAPER320_Q_SEQUENCE_LENGTH,
            "trusted_execution_budget": PAPER320_Q_SEQUENCE_LENGTH,
        }
    )
    return FormalWorkloadPlan(
        workload=FormalWorkload(
            workload_id=spec.case_id,
            contract=contract,
            case_specs=members,
            rhs_seeds=[0],
            provenance_sha256s=[
                canonical_sha256(member.model_dump(mode="json")) for member in members
            ],
        ),
        research_questions=["RQ3_Q"],
        fixed_action=_fixed_action(row, setup_operation="rebuild"),
        q_rebuild_rule="rebuild_each_system",
    )


def _contract(
    row: dict[str, Any], *, regime: str, system_count: int, rhs_count: int
) -> WorkloadContract:
    metadata = dict(row["metadata"])
    per_action_timeout = float(metadata["max_solver_time_sec"])
    budget = int(metadata["budget"])
    return WorkloadContract(
        contract_id=f"paper320::{row['contract_id']}",
        regime=regime,
        system_count=system_count,
        rhs_count=rhs_count,
        target_tolerance=float(metadata["target_accuracy"]),
        coverage_threshold=1.0,
        coverage_weights=[1.0] * (system_count * rhs_count),
        missing_result_rule="failure",
        admissible_solvers=["cg", "minres", "gmres", "fgmres", "lgmres", "bicgstab", "direct"],
        admissible_preconditioners=["none", "jacobi", "ilu", "ilu_k", "pyamg_sa"],
        available_backends=["scipy", "scipy_pyamg"],
        peak_memory_bytes=int(metadata["memory_limit_bytes"]),
        per_action_timeout_sec=per_action_timeout,
        workload_deadline_sec=per_action_timeout * max(budget, system_count),
        workload_deadline_scope="trusted_numerical_worker",
        proposal_budget=budget,
        trusted_execution_budget=budget,
        allow_direct=bool(metadata.get("allow_direct", False)),
        incumbent_min_absolute_improvement_sec=0.0,
        incumbent_min_relative_improvement=0.0,
        memory_contract_scope="incremental_numerical_rss",
        time_contract_scope="numerical_lifecycle",
        deployment_repetitions=1,
        search_stopping_rule="fixed_horizon",
    )


def _fixed_action(
    row: dict[str, Any], *, setup_operation: str
) -> FormalActionProposal:
    metadata = dict(row["metadata"])
    if metadata.get("is_spd"):
        solver, preconditioner, backend = "cg", "pyamg_sa", "scipy_pyamg"
    elif metadata.get("is_symmetric") and metadata.get("is_indefinite"):
        solver, preconditioner, backend = "minres", "none", "scipy"
    else:
        solver, preconditioner, backend = "gmres", "ilu", "scipy"
    return FormalActionProposal(
        kind="action",
        action=SolverActionSpec(
            solver=solver,
            preconditioner=preconditioner,
            backend=backend,
            scaling="none",
            restart=40 if solver in {"gmres", "fgmres"} else None,
            maxiter=1000,
            preconditioner_options={},
        ),
        lifecycle=FormalLifecycleIntent(
            initial_guess="zero",
            setup_operation=setup_operation,
        ),
    )


def _sequence_members(spec: BenchmarkCaseSpec, contract_id: str) -> list[BenchmarkCaseSpec]:
    base_params = dict(spec.params)
    metadata = dict(base_params.pop("metadata", {}))
    members = []
    for index in range(PAPER320_Q_SEQUENCE_LENGTH):
        params = _sequence_params(
            generator=spec.generator,
            base=base_params,
            contract_id=contract_id,
            index=index,
        )
        params["metadata"] = {
            **metadata,
            "family": spec.case_id,
            "matrix_origin": "paper320_current_runtime_sequence_adapter",
        }
        params["paper320_provenance"] = {
            "paper320_source_case_id": spec.case_id,
            "paper320_sequence_contract": contract_id,
            "paper320_sequence_position": index,
        }
        members.append(
            BenchmarkCaseSpec(
                case_id=f"{spec.case_id}::system={index}",
                generator=spec.generator,
                params=params,
            )
        )
    return members


def _sequence_params(
    *, generator: str, base: dict[str, Any], contract_id: str, index: int
) -> dict[str, Any]:
    params = dict(base)
    if contract_id == "q3_setup_reuse_probe":
        return params
    gradual = [0.92, 0.96, 0.99, 1.01, 1.04, 1.08]
    switched = [0.8, 0.8, 0.8, 1.8, 1.8, 1.8]
    factor = (gradual if contract_id == "q1_slow_drift" else switched)[index]
    key = {
        "implicit_heat_2d": "dt",
        "convection_diffusion_2d": "convection_strength",
        "shifted_graph_laplacian": "shift",
        "diagonal_dominant": "density",
        "badly_scaled_spd": "condition_scale",
    }.get(generator)
    if key is not None:
        params[key] = float(base[key]) * factor
    elif generator == "block_saddle_point":
        params["seed"] = int(base["seed"]) + index
    else:
        raise ValueError(f"no Paper320 Q adapter for generator {generator!r}")
    return params


def _contract_id(workload_id: str) -> str:
    return workload_id.rsplit("__", 1)[-1]

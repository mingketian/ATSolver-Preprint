"""Frozen, provenance-bound real-execution placebo feedback for F2."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.feedback import (
    STRUCTURED_ALLOWLIST,
    build_feedback_payload,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    is_advisor_population,
)
from agentic_solver.formal_protocol.projector import project_public_feedback
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan
from agentic_solver.schemas import StrictModel


class FrozenPlaceboRecord(StrictModel):
    schema_version: str = "atsolver.rq2-placebo-record.v2"
    record_sha256: str
    source_provenance_sha256: str
    source_provenance_block_sha256: str | None = None
    source_regime: str
    source_failure_stage: str
    source_contract_stratum_sha256: str
    available_field_names: list[str]
    structured_serialized_length: int = Field(ge=0)
    public_feedback: dict


class FrozenPlaceboBank(StrictModel):
    bank_id: str
    records: list[FrozenPlaceboRecord] = Field(min_length=1)
    bank_sha256: str | None = None


def build_placebo_bank(
    *,
    campaign_root: Path,
    bank_id: str,
    population_manifest: Path | None = None,
) -> FrozenPlaceboBank:
    population_rows = _population_rows(population_manifest)
    expected_source_split = _feedback_source_split(population_manifest)
    records_by_hash: dict[str, FrozenPlaceboRecord] = {}
    for path in sorted(campaign_root.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        if campaign.integrity_violations:
            raise ValueError(f"placebo source campaign has integrity violations: {campaign.campaign_id}")
        if campaign.evidence_tier not in {"development", "experience_corpus"}:
            continue
        provenance_by_workload = {
            workload.workload_id: workload.provenance_sha256s
            for workload in campaign.private_workloads
        }
        contract_by_workload = {
            workload.workload_id: workload.contract
            for workload in campaign.private_workloads
        }
        for isolated_rows in campaign.arm_results.values():
            for isolated in isolated_rows:
                result = isolated.result
                if result is None:
                    continue
                provenance = provenance_by_workload.get(result.run.workload_id) or []
                if len(provenance) != 1:
                    continue
                source_row = population_rows.get(provenance[0])
                if population_manifest is not None and (
                    source_row is None
                    or source_row.get("split") != expected_source_split
                    or not source_row.get("split_group")
                ):
                    raise ValueError(
                        "formal placebo source is absent from the declared feedback-source split: "
                        f"{result.run.workload_id}"
                    )
                provenance_block = (
                    str(source_row["split_group"]) if source_row is not None else None
                )
                contract = contract_by_workload[result.run.workload_id]
                for execution in result.run.executions:
                    if execution.accepted:
                        continue
                    feedback = project_public_feedback(
                        {
                            "accepted": False,
                            "failure_label": execution.failure_label or "unknown",
                            "true_relative_residual": execution.true_relative_residual,
                            "residual_ratio_to_target": (
                                execution.true_relative_residual / contract.target_tolerance
                                if execution.true_relative_residual is not None
                                else None
                            ),
                            "preprocess_time_sec": execution.preprocess_time_sec,
                            "setup_time_sec": execution.setup_time_sec,
                            "solve_time_sec": execution.solve_time_sec,
                            "verify_time_sec": execution.verify_time_sec,
                            "peak_rss_bytes": execution.peak_rss_bytes,
                            "matvec_count": execution.matvec_count,
                            "preconditioner_apply_count": execution.preconditioner_apply_count,
                            "factor_nnz": execution.factor_nnz,
                            "fill_ratio": execution.fill_ratio,
                            "failure_stage": _failure_stage(execution.failure_label or "unknown"),
                        }
                    )
                    failure_stage = _failure_stage(
                        execution.failure_label or "unknown"
                    )
                    contract_stratum = contract_stratum_sha256(contract)
                    structured_length = build_feedback_payload(
                        arm="structured",
                        parent_artifact_sha256="0" * 64,
                        parent_action_sha256="0" * 64,
                        parent_outcome_sha256="0" * 64,
                        public_result=feedback,
                    ).serialized_length
                    payload = {
                        "schema_version": "atsolver.rq2-placebo-record.v2",
                        "source_provenance_sha256": provenance[0],
                        **(
                            {"source_provenance_block_sha256": provenance_block}
                            if provenance_block is not None
                            else {}
                        ),
                        "source_regime": contract.regime,
                        "source_failure_stage": failure_stage,
                        "source_contract_stratum_sha256": contract_stratum,
                        "available_field_names": list(STRUCTURED_ALLOWLIST),
                        "structured_serialized_length": structured_length,
                        "public_feedback": feedback,
                    }
                    record_hash = canonical_sha256(payload)
                    records_by_hash[record_hash] = FrozenPlaceboRecord(
                        record_sha256=record_hash,
                        source_provenance_sha256=provenance[0],
                        source_provenance_block_sha256=provenance_block,
                        source_regime=contract.regime,
                        source_failure_stage=failure_stage,
                        source_contract_stratum_sha256=contract_stratum,
                        available_field_names=list(STRUCTURED_ALLOWLIST),
                        structured_serialized_length=structured_length,
                        public_feedback=feedback,
                    )
    if not records_by_hash:
        raise ValueError("no real failed development/corpus executions were available for the F2 placebo bank")
    return bind_placebo_bank(
        FrozenPlaceboBank(bank_id=bank_id, records=[records_by_hash[key] for key in sorted(records_by_hash)])
    )


def bind_placebo_bank(bank: FrozenPlaceboBank) -> FrozenPlaceboBank:
    payload = bank.model_copy(update={"bank_sha256": None})
    return bank.model_copy(update={"bank_sha256": canonical_sha256(payload)})


def verify_placebo_bank(bank: FrozenPlaceboBank) -> bool:
    if not bank.bank_sha256 or bind_placebo_bank(bank).bank_sha256 != bank.bank_sha256:
        return False
    return all(
        record.record_sha256
        == canonical_sha256(
            {
                "schema_version": record.schema_version,
                "source_provenance_sha256": record.source_provenance_sha256,
                **(
                    {
                        "source_provenance_block_sha256": (
                            record.source_provenance_block_sha256
                        )
                    }
                    if record.source_provenance_block_sha256 is not None
                    else {}
                ),
                "source_regime": record.source_regime,
                "source_failure_stage": record.source_failure_stage,
                "source_contract_stratum_sha256": (
                    record.source_contract_stratum_sha256
                ),
                "available_field_names": record.available_field_names,
                "structured_serialized_length": record.structured_serialized_length,
                "public_feedback": record.public_feedback,
            }
        )
        for record in bank.records
    )


def attach_placebos_to_plan(
    *,
    plan: FormalCampaignPlan,
    bank: FrozenPlaceboBank,
    population_manifest: Path | None = None,
    bank_path_in_plan: str | None = None,
) -> tuple[FormalCampaignPlan, int]:
    """Bind a frozen feedback bank without selecting a pre-outcome placebo.

    The parent failure stage is unknown when the plan is assembled. Selection
    therefore happens deterministically after the parent artifact is frozen.
    This function only proves that every RQ2 workload has disjoint bank support.
    """
    if plan.purpose != "formal_evaluation" or plan.status != "draft":
        raise ValueError("placebos may only be attached to a draft formal_evaluation plan")
    if not verify_placebo_bank(bank):
        raise ValueError("placebo bank hash mismatch")
    population_rows = _population_rows(population_manifest)
    updated = []
    attached = 0
    for workload_plan in plan.workloads:
        if "RQ2_F2" not in workload_plan.research_questions:
            updated.append(workload_plan)
            continue
        evaluation_sources = set(workload_plan.workload.provenance_sha256s)
        evaluation_blocks = {
            str(population_rows[source]["split_group"])
            for source in evaluation_sources
            if source in population_rows and population_rows[source].get("split_group")
        }
        if population_manifest is not None and len(evaluation_blocks) != len(
            evaluation_sources
        ):
            raise ValueError(
                f"evaluation provenance block missing for {workload_plan.workload.workload_id}"
            )
        candidates = placebo_candidates_for_workload(
            bank=bank,
            workload=workload_plan.workload,
            forbidden_provenance_blocks=evaluation_blocks,
        )
        if not candidates:
            raise ValueError(f"no disjoint placebo record for {workload_plan.workload.workload_id}")
        updated.append(
            workload_plan.model_copy(
                update={
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                }
            )
        )
        attached += 1
    panel = {
        **dict(plan.evaluation_panel),
        "placebo_matching_policy": (
            "post_parent_exact_failure_stage_regime_contract_stratum_fixed_schema_v3"
        ),
        "placebo_bank_sha256": bank.bank_sha256,
        "placebo_selected_after_parent_artifact_freeze": True,
    }
    return bind_campaign_plan(
        plan.model_copy(
            update={
                "workloads": updated,
                "evaluation_panel": panel,
                "f2_placebo_bank_path": (
                    bank_path_in_plan or plan.f2_placebo_bank_path
                ),
                "plan_sha256": None,
            }
        )
    ), attached


def select_matched_placebo_record(
    *,
    bank: FrozenPlaceboBank,
    workload,
    trusted_parent_outcome: dict,
    campaign_id: str,
    forbidden_provenance_blocks: set[str] | None = None,
) -> FrozenPlaceboRecord:
    """Select one real disjoint failure after the parent outcome is frozen."""

    if not verify_placebo_bank(bank):
        raise ValueError("placebo bank hash mismatch")
    parent_stage = feedback_failure_stage(trusted_parent_outcome)
    candidates = [
        record
        for record in placebo_candidates_for_workload(
            bank=bank,
            workload=workload,
            forbidden_provenance_blocks=forbidden_provenance_blocks,
        )
        if record.source_failure_stage == parent_stage
        and record.available_field_names == list(STRUCTURED_ALLOWLIST)
    ]
    if not candidates:
        raise ValueError(
            "no exact stage/schema-matched disjoint placebo for "
            f"{workload.workload_id}: stage={parent_stage}"
        )
    ordered = sorted(candidates, key=lambda record: record.record_sha256)
    selector = canonical_sha256(
        {
            "bank_sha256": bank.bank_sha256,
            "campaign_id": campaign_id,
            "parent_outcome_sha256": canonical_sha256(trusted_parent_outcome),
        }
    )
    return ordered[int(selector[:16], 16) % len(ordered)]


def placebo_candidates_for_workload(
    *,
    bank: FrozenPlaceboBank,
    workload,
    forbidden_provenance_blocks: set[str] | None = None,
) -> list[FrozenPlaceboRecord]:
    """Return provenance-disjoint records matching public workload strata."""

    evaluation_sources = set(workload.provenance_sha256s)
    forbidden_blocks = forbidden_provenance_blocks or set()
    return [
        record
        for record in bank.records
        if record.source_provenance_sha256 not in evaluation_sources
        and record.source_regime == workload.contract.regime
        and record.source_contract_stratum_sha256
        == contract_stratum_sha256(workload.contract)
        and (
            not forbidden_blocks
            or (
                record.source_provenance_block_sha256 is not None
                and record.source_provenance_block_sha256 not in forbidden_blocks
            )
        )
    ]


def feedback_failure_stage(feedback: dict) -> str:
    """Return the frozen coarse stage used for placebo matching."""

    declared = str(feedback.get("failure_stage") or "").strip()
    if declared in {"setup", "solve", "verify", "resource_contract"}:
        return declared
    if "setup" in declared:
        return "setup"
    if "solve" in declared or "convergence" in declared:
        return "solve"
    if "verify" in declared or "residual" in declared:
        return "verify"
    if "resource" in declared or "deadline" in declared or "memory" in declared:
        return "resource_contract"
    return _failure_stage(str(feedback.get("failure_label") or "unknown"))


def _population_rows(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("placebo population manifest has no rows")
    if is_advisor_population(payload):
        return {
            advisor_family_sha256(row): {
                **row,
                # RQ2 uses family blocks both for bootstrap grouping and for
                # the stronger no-same-family placebo exclusion.
                "split_group": advisor_family_sha256(row),
            }
            for row in rows
            if isinstance(row, dict) and row.get("family_id")
        }
    return {
        str(row["benchmark_spec_sha256"]): row
        for row in rows
        if isinstance(row, dict) and row.get("benchmark_spec_sha256")
    }


def _feedback_source_split(path: Path | None) -> str:
    if path is None:
        return "experience_corpus"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if is_advisor_population(payload):
        return "development"
    if payload.get("schema_version") == "atsolver-unified-smq-rq2-feedback-population-v1":
        return "development_feedback_source"
    return "experience_corpus"


def _failure_stage(label: str) -> str:
    if "preconditioner" in label:
        return "setup"
    if label in {
        "timeout",
        "action_timeout",
        "numerical_lifecycle_timeout",
        "stagnation",
        "breakdown",
        "solver_exception",
    }:
        return "solve"
    if label in {
        "true_residual_rejection",
        "non_finite_solution",
        "non_finite_true_residual",
        "assumption_mismatch",
    }:
        return "verify"
    if label == "workload_deadline_exceeded":
        return "resource_contract"
    return "unknown"


def contract_stratum_sha256(contract) -> str:
    """Match placebo sources on prespecified public contract structure."""

    return canonical_sha256(
        {
            "regime": contract.regime,
            "target_tolerance": contract.target_tolerance,
            "coverage_threshold": contract.coverage_threshold,
            "memory_constrained": contract.peak_memory_bytes is not None,
            "deadline_constrained": contract.workload_deadline_sec is not None,
        }
    )

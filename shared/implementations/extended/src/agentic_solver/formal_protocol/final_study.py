"""Validated manifest and execution helpers for the complete ATSolver study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.schemas import StrictModel


StudyStage = Literal[
    "core",
    "matched_call_ablation",
    "mechanism",
    "control_calibration",
    "feedback_bank",
    "rag_corpus",
    "rag_query",
    # The three contributions added in 2026-09: the input channel, the contract
    # parameters the controller must respond to, and retrieval promoted from an
    # extension to a claim.
    "multimodal",
    "resource_sweep",
    "retrieval",
    "sensitivity",
    "compatibility",
]
StudyRunner = Literal[
    "core",
    "formal",
    "control_calibration",
    "feedback_bank",
    "rag_corpus",
    "rag_query",
]


# One public execution order for the paper artifact. Confirmatory C1--C5 jobs
# are intentionally first. Development-only source jobs appear exactly where
# they are needed to construct an auditable dependent asset.
PAPER_EXECUTION_ORDER = (
    "core_fixed_default",
    "core_direct_one_shot",
    "core_direct_best_of_n",
    "core_expert_guided_one_shot",
    "core_expert_guided_best_of_n",
    "core_atsolver",
    "core_best_of_n_seeded_atsolver",
    "mechanism_rq1_matched_feedback",
    "rq2_feedback_bank_source",
    "mechanism_rq2_fixed_parent",
    "c2_multimodal_channels",
    "c3_memory_cap_sweep",
    "c3_tolerance_sweep",
    "c3_fill_sweep",
    "c4_experience_corpus",
    "c4_retrieval_channels",
    "rq3_m_control_calibration",
    "mechanism_rq3_m_amortization",
    "mechanism_rq3_q_lifecycle",
    "mechanism_rq3_q_policy_transition",
    "sensitivity_rq1_budget_2",
    "sensitivity_rq1_budget_6",
    "sensitivity_repair_slack_2",
    "sensitivity_repair_slack_6",
    "sensitivity_best_of_n_width_6",
    "sensitivity_best_of_n_width_12",
    "sensitivity_frontier_width_3",
    "ablation_independent_best_of_total_calls",
)


class FinalStudyJob(StrictModel):
    job_id: str = Field(min_length=1)
    stage: StudyStage
    evidence_tier: str = Field(min_length=1)
    candidate_plan: str | None = None
    frozen_plan: str | None = None
    population_manifest: str
    runner: StudyRunner
    dependencies: list[str] = Field(default_factory=list)
    blocked_reason: str | None = None
    required_for_primary_claim: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def validate_plan_source(self) -> "FinalStudyJob":
        if self.candidate_plan is None and self.frozen_plan is None and self.blocked_reason is None:
            raise ValueError("a job without a plan must declare why it is blocked")
        return self


class FinalStudySpec(StrictModel):
    schema_version: Literal[
        "atsolver-final-research-study-v1",
        "atsolver-primary-matched-feedback-study-v2",
        "atsolver-four-contribution-study-v3",
        "atsolver-five-contribution-study-v4",
    ] = (
        "atsolver-primary-matched-feedback-study-v2"
    )
    study_id: str
    spec_role: Literal["generation_blueprint", "generated_execution_spec"] = (
        "generation_blueprint"
    )
    primary_population: str
    primary_regime_counts: dict[str, int]
    secondary_regime_counts: dict[str, int] = Field(default_factory=dict)
    primary_research_questions: list[str] = Field(default_factory=list)
    primary_contrasts: list[str] = Field(default_factory=list)
    secondary_extensions: list[str] = Field(default_factory=list)
    provider_repetition_labels: list[int]
    bootstrap_samples: int = Field(default=10000, ge=100)
    bootstrap_seed: int
    pooling_rule: Literal[
        "evidence_tiers_remain_separate_and_nested_variants_are_nonindependent"
    ] = "evidence_tiers_remain_separate_and_nested_variants_are_nonindependent"
    jobs: list[FinalStudyJob]

    @model_validator(mode="after")
    def validate_graph(self) -> "FinalStudySpec":
        if len(set(self.provider_repetition_labels)) != len(self.provider_repetition_labels):
            raise ValueError("provider repetition labels must be unique")
        ids = [job.job_id for job in self.jobs]
        if len(ids) != len(set(ids)):
            raise ValueError("study job IDs must be unique")
        known = set(ids)
        for job in self.jobs:
            missing = sorted(set(job.dependencies) - known)
            if missing:
                raise ValueError(f"{job.job_id} has unknown dependencies: {missing}")
            if job.job_id in job.dependencies:
                raise ValueError(f"{job.job_id} depends on itself")
        _assert_acyclic(self.jobs)
        required_core = {
            "fixed_default",
            "direct_one_shot",
            "direct_best_of_n",
            "expert_guided_one_shot",
            "expert_guided_best_of_n",
            "atsolver",
            "best_of_n_seeded_atsolver",
        }
        declared_core = {job.job_id.removeprefix("core_") for job in self.jobs if job.stage == "core"}
        if declared_core != required_core:
            raise ValueError(
                "core job set drift: "
                f"missing={sorted(required_core - declared_core)}, "
                f"extra={sorted(declared_core - required_core)}"
            )
        if self.schema_version == "atsolver-primary-matched-feedback-study-v2":
            if self.primary_research_questions != ["RQ1", "RQ2", "RQ3_M"]:
                raise ValueError("v2 primary questions must be RQ1, RQ2, and RQ3_M")
            required_jobs = {
                job.job_id for job in self.jobs if job.required_for_primary_claim
            }
            if required_jobs != {
                "mechanism_rq1_matched_feedback",
                "mechanism_rq2_fixed_parent",
                "mechanism_rq3_m_amortization",
            }:
                raise ValueError("v2 primary job boundary drift")
        if self.schema_version == "atsolver-four-contribution-study-v3":
            # C1 contains the matched free-running ladder and its fixed-parent
            # attribution control. RQ3-M remains a separate retained claim;
            # C2--C4 are the advisor's three new contributions.
            if self.primary_research_questions != ["C1", "C2", "C3", "C4", "RQ3_M"]:
                raise ValueError(
                    "v3 primary questions must be C1--C4 plus retained RQ3_M"
                )
            required_jobs = {
                job.job_id for job in self.jobs if job.required_for_primary_claim
            }
            if required_jobs != {
                "mechanism_rq1_matched_feedback",
                "mechanism_rq2_fixed_parent",
                "mechanism_rq3_m_amortization",
                "c2_multimodal_channels",
                "c3_memory_cap_sweep",
                "c4_retrieval_channels",
            }:
                raise ValueError("v3 primary job boundary drift")
        if self.schema_version == "atsolver-five-contribution-study-v4":
            if self.primary_research_questions != ["C1", "C2", "C3", "C4", "C5"]:
                raise ValueError("v4 primary questions must be C1--C5")
            required_jobs = {
                job.job_id for job in self.jobs if job.required_for_primary_claim
            }
            if required_jobs != {
                "mechanism_rq1_matched_feedback",
                "mechanism_rq2_fixed_parent",
                "c2_multimodal_channels",
                "c3_memory_cap_sweep",
                "c4_retrieval_channels",
                "mechanism_rq3_m_amortization",
                "mechanism_rq3_q_lifecycle",
                "mechanism_rq3_q_policy_transition",
            }:
                raise ValueError("v4 primary job boundary drift")
        return self

    def job(self, job_id: str) -> FinalStudyJob:
        try:
            return next(job for job in self.jobs if job.job_id == job_id)
        except StopIteration as exc:
            raise ValueError(f"unknown study job: {job_id}") from exc


def load_final_study_spec(path: Path) -> FinalStudySpec:
    return FinalStudySpec.model_validate_json(path.read_text(encoding="utf-8"))


def study_status(*, spec: FinalStudySpec, repo_root: Path) -> dict:
    rows = []
    for job in spec.jobs:
        candidate = _resolved(repo_root, job.candidate_plan)
        frozen = _resolved(repo_root, job.frozen_plan)
        population = _resolved(repo_root, job.population_manifest)
        selected = frozen or candidate
        plan_status = None
        plan_seeds = None
        plan_protocol = None
        plan_error = None
        if selected is not None and selected.is_file():
            try:
                plan = load_campaign_plan(selected, require_frozen=False)
                plan_status = plan.status
                plan_seeds = list(plan.seeds)
                plan_protocol = plan.protocol_sha256
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                plan_error = str(exc)
        elif selected is not None:
            plan_error = "plan_file_missing"
        frozen_ready = False
        if frozen is not None and frozen.is_file():
            try:
                load_campaign_plan(frozen, require_frozen=True)
                frozen_ready = True
            except (ValueError, OSError) as exc:
                plan_error = str(exc)
        labels_match = plan_seeds == spec.provider_repetition_labels if plan_seeds is not None else False
        rows.append(
            {
                "job_id": job.job_id,
                "stage": job.stage,
                "evidence_tier": job.evidence_tier,
                "candidate_plan": str(candidate) if candidate is not None else None,
                "frozen_plan": str(frozen) if frozen is not None else None,
                "population_manifest": str(population),
                "population_exists": population.is_file(),
                "plan_status": plan_status,
                "plan_protocol_sha256": plan_protocol,
                "provider_repetition_labels": plan_seeds,
                "repetition_labels_match_spec": labels_match,
                "blocked_reason": job.blocked_reason,
                "plan_error": plan_error,
                "runnable_formal": bool(
                    frozen_ready
                    and population.is_file()
                    and labels_match
                    and job.blocked_reason is None
                ),
            }
        )
    return {
        "schema_version": "atsolver-final-research-study-status-v1",
        "study_id": spec.study_id,
        "primary_population": spec.primary_population,
        "primary_regime_counts": spec.primary_regime_counts,
        "secondary_regime_counts": spec.secondary_regime_counts,
        "primary_research_questions": spec.primary_research_questions,
        "primary_contrasts": spec.primary_contrasts,
        "secondary_extensions": spec.secondary_extensions,
        "provider_repetition_labels": spec.provider_repetition_labels,
        "bootstrap_samples": spec.bootstrap_samples,
        "pooling_rule": spec.pooling_rule,
        "job_count": len(rows),
        "runnable_job_count": sum(bool(row["runnable_formal"]) for row in rows),
        "jobs": rows,
    }


def resolve_job_paths(
    *,
    job: FinalStudyJob,
    repo_root: Path,
    plan_override: Path | None = None,
    population_override: Path | None = None,
) -> tuple[Path, Path]:
    plan = (
        plan_override.resolve()
        if plan_override is not None
        else _resolved(repo_root, job.frozen_plan)
    )
    if plan is None:
        raise ValueError(
            f"{job.job_id} has no frozen plan; review, bind, approve, and seal its candidate first"
        )
    population = (
        population_override.resolve()
        if population_override is not None
        else _resolved(repo_root, job.population_manifest)
    )
    if population is None:
        raise ValueError(f"{job.job_id} has no population manifest")
    if job.blocked_reason is not None:
        raise ValueError(f"{job.job_id} is blocked: {job.blocked_reason}")
    if not plan.is_file() or not population.is_file():
        raise ValueError(
            f"missing plan or population for {job.job_id}: plan={plan}, population={population}"
        )
    load_campaign_plan(plan, require_frozen=True)
    return plan, population


def paper_execution_jobs(
    spec: FinalStudySpec, *, include_compatibility: bool = True
) -> list[FinalStudyJob]:
    """Return the complete study in its prespecified, non-Cartesian order."""

    jobs = {job.job_id: job for job in spec.jobs}
    missing = [job_id for job_id in PAPER_EXECUTION_ORDER if job_id not in jobs]
    extra = sorted(set(jobs) - set(PAPER_EXECUTION_ORDER))
    if missing or extra:
        raise ValueError(
            "study execution-order drift: "
            f"missing={missing}, extra={extra}"
        )
    return [
        jobs[job_id]
        for job_id in PAPER_EXECUTION_ORDER
        if include_compatibility or jobs[job_id].stage != "compatibility"
    ]


def _resolved(repo_root: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _assert_acyclic(jobs: list[FinalStudyJob]) -> None:
    dependencies = {job.job_id: set(job.dependencies) for job in jobs}
    complete: set[str] = set()
    while len(complete) < len(jobs):
        ready = {
            job_id
            for job_id, required in dependencies.items()
            if job_id not in complete and required <= complete
        }
        if not ready:
            raise ValueError("study dependency graph contains a cycle")
        complete.update(ready)


__all__ = [
    "FinalStudyJob",
    "FinalStudySpec",
    "PAPER_EXECUTION_ORDER",
    "load_final_study_spec",
    "paper_execution_jobs",
    "resolve_job_paths",
    "study_status",
]

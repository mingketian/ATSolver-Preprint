"""Development-only cost-aware search over parameterized solver actions.

This module is deliberately execution-grounded: every candidate is converted
into a ``WorkflowSpec``, checked by the deterministic policy validation layer,
executed by the SciPy/PyAMG backend, and accepted only by the true-residual
validator.  The search layer is the bridge between typed LLM plans and the
teacher's requested time/computation/memory-aware policy optimization.

The deterministic ``seed`` and ``booster_refinement`` candidates in this file
are diagnostics for backend coverage and finite-reference frontiers. They are
not the formal paper method and are never imported by ``formal_protocol``. The
formal method uses one MiniMax typed action per charged slot, trusted execution,
structured verifier feedback, and a subsequent MiniMax revision.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from agentic_solver.backends.scipy_backend import execute_scipy_workflow
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.schemas import (
    ExecutionTrace,
    FailureLabel,
    MatrixProfile,
    ProblemMetadata,
    SolverActionSpec,
    SolverPolicy,
    StrictModel,
    ValidationResult,
    WorkflowSpec,
)
from agentic_solver.solver_policy import action_to_workflow_spec, normalize_solver_action, policy_actions, solver_policy_hash
from agentic_solver.validation.failures import classify_failure
from agentic_solver.validation.validator import validate_solution
from agentic_solver.workflows.constraints import workflow_hard_constraint_violations
from agentic_solver.workflows.grammar import InvalidWorkflowError, validate_workflow_spec
from agentic_solver.workflows.policy_validation import policy_validation_event, validate_policy_workflow

CandidateSource = Literal["provider_policy", "seed", "booster_refinement"]
TrialStatus = Literal["executed", "rejected_by_policy_validation", "rejected_by_user_constraints"]


class CostAwareSearchConfig(StrictModel):
    """Runtime controls for cost-aware policy search."""

    candidate_budget: int = 4
    refinement_budget: int = 4
    target_tolerance: float = 1e-8
    llm_latency_sec: float = 0.0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    token_cost_weight_sec_per_1k_tokens: float = 0.0
    memory_cost_weight_sec_per_mb: float = 0.0
    prefer_direct_last: bool = True
    include_direct_fallback: bool = True


class PolicySearchCandidate(StrictModel):
    """One parameterized action candidate considered by the search controller."""

    candidate_id: str
    source: CandidateSource
    action: SolverActionSpec
    workflow_id: str
    parent_candidate_id: str | None = None
    rationale: str


class PolicyCostBreakdown(StrictModel):
    """Unified cost accounting for one candidate trial."""

    preprocess_time_sec: float = 0.0
    setup_time_sec: float = 0.0
    solve_time_sec: float = 0.0
    verify_time_sec: float = 0.0
    deployment_solver_time_sec: float = 0.0
    verified_deployment_time_sec: float = 0.0
    memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None
    token_cost_equivalent_sec: float = 0.0
    weighted_memory_cost_sec: float = 0.0
    weighted_candidate_score_sec: float = 0.0


class PolicySearchTrial(StrictModel):
    """One validated, rejected, or failed candidate trial."""

    candidate: PolicySearchCandidate
    workflow: WorkflowSpec
    status: TrialStatus
    accepted: bool = False
    validation_reasons: list[str] = Field(default_factory=list)
    failure_label: str | None = None
    true_relative_residual: float | None = None
    residual_ratio_to_target: float | None = None
    iterations: int | None = None
    policy_validation_events: list[dict[str, Any]] = Field(default_factory=list)
    cost: PolicyCostBreakdown = Field(default_factory=PolicyCostBreakdown)


class BreakEvenAnalysis(StrictModel):
    """Estimated RHS count where shared setup beats rebuilding each RHS."""

    shared_workflow_id: str
    no_reuse_workflow_id: str
    shared_setup_once_sec: float
    shared_solve_per_rhs_sec: float
    no_reuse_total_per_rhs_sec: float
    break_even_rhs_count: int | None
    interpretation: str


class PolicySearchSummary(StrictModel):
    """Compact summary of the cost-aware search result."""

    case_id: str
    profile_status: str
    trial_count: int
    executed_trial_count: int
    accepted_trial_count: int
    provider_policy_candidate_count: int = 0
    seed_candidate_count: int = 0
    booster_refinement_candidate_count: int = 0
    best_candidate_id: str | None
    best_workflow_id: str | None
    best_solver: str | None
    best_preconditioner: str | None
    best_options: dict[str, Any] = Field(default_factory=dict)
    best_verified_deployment_time_sec: float | None = None
    first_accepted_candidate_id: str | None = None
    first_accepted_workflow_id: str | None = None
    first_accepted_verified_deployment_time_sec: float | None = None
    best_improvement_vs_first_accepted_sec: float | None = None
    best_improvement_vs_first_accepted_fraction: float | None = None
    observed_search_time_sec: float
    online_time_to_solution_sec: float | None = None
    offline_tuning_plus_deploy_score_sec: float | None = None
    llm_latency_sec: float = 0.0
    llm_total_tokens: int = 0
    token_cost_equivalent_sec: float = 0.0
    fail_closed_reason: str | None = None


class CostAwarePolicySearchResult(StrictModel):
    """Full artifact for one cost-aware search run."""

    search_id: str
    case_id: str
    matrix_profile: MatrixProfile
    metadata: ProblemMetadata
    config: CostAwareSearchConfig
    candidates: list[PolicySearchCandidate]
    trials: list[PolicySearchTrial]
    summary: PolicySearchSummary


class CostAwareSearchArtifacts(StrictModel):
    """Paths written by one cost-aware search run."""

    search_id: str
    output_dir: str
    summary_json: str
    trials_json: str
    trials_csv: str
    search_tree_json: str | None = None
    search_tree_md: str | None = None
    report_md: str


def run_cost_aware_policy_search_for_spec(
    *,
    search_id: str,
    case_spec: BenchmarkCaseSpec,
    config: CostAwareSearchConfig | None = None,
    provider_policies: list[SolverPolicy | dict[str, Any]] | None = None,
    output_dir: Path | None = None,
) -> tuple[CostAwarePolicySearchResult, CostAwareSearchArtifacts | None]:
    """Materialize a benchmark case, run search, and optionally write artifacts."""
    case = materialize_case(case_spec)
    return run_cost_aware_policy_search(
        search_id=search_id,
        case=case,
        config=config or CostAwareSearchConfig(),
        provider_policies=provider_policies,
        output_dir=output_dir,
    )


def run_cost_aware_policy_search(
    *,
    search_id: str,
    case: MatrixCase,
    config: CostAwareSearchConfig | None = None,
    provider_policies: list[SolverPolicy | dict[str, Any]] | None = None,
    output_dir: Path | None = None,
) -> tuple[CostAwarePolicySearchResult, CostAwareSearchArtifacts | None]:
    """Run a shallow cost-aware candidate/refinement search on one case."""
    config = config or CostAwareSearchConfig()
    profile = profile_matrix(case)
    token_cost = _token_cost_equivalent_sec(config)
    fail_closed_reason = _early_fail_closed_reason(profile)
    if fail_closed_reason is not None:
        result = CostAwarePolicySearchResult(
            search_id=search_id,
            case_id=case.case_id,
            matrix_profile=profile,
            metadata=case.metadata,
            config=config,
            candidates=[],
            trials=[],
            summary=PolicySearchSummary(
                case_id=case.case_id,
                profile_status="early_fail_closed",
                trial_count=0,
                executed_trial_count=0,
                accepted_trial_count=0,
                provider_policy_candidate_count=0,
                seed_candidate_count=0,
                booster_refinement_candidate_count=0,
                best_candidate_id=None,
                best_workflow_id=None,
                best_solver=None,
                best_preconditioner=None,
                best_options={},
                best_verified_deployment_time_sec=None,
                observed_search_time_sec=config.llm_latency_sec + token_cost,
                online_time_to_solution_sec=None,
                offline_tuning_plus_deploy_score_sec=None,
                llm_latency_sec=config.llm_latency_sec,
                llm_total_tokens=config.llm_prompt_tokens + config.llm_completion_tokens,
                token_cost_equivalent_sec=token_cost,
                fail_closed_reason=fail_closed_reason,
            ),
        )
        return result, _write_artifacts(output_dir, result) if output_dir is not None else None

    provider_candidates = generate_provider_policy_candidates(
        provider_policies or [],
        case.metadata,
        profile,
        config=config,
    )
    seed_candidates = generate_seed_candidates(case.metadata, profile, config=config)
    candidates = _merge_provider_and_seed_candidates(provider_candidates, seed_candidates)
    trials: list[PolicySearchTrial] = []
    seen = {candidate.candidate_id for candidate in candidates}
    for candidate in candidates[: config.candidate_budget]:
        trials.append(_run_candidate(case, profile, candidate, config))

    refinements = generate_booster_refinements(case.metadata, profile, trials, config=config)
    unique_refinements = [candidate for candidate in refinements if candidate.candidate_id not in seen]
    for candidate in unique_refinements[: config.refinement_budget]:
        seen.add(candidate.candidate_id)
        trials.append(_run_candidate(case, profile, candidate, config))

    best = _best_accepted_trial(trials)
    first_accepted = _first_accepted_trial(trials)
    improvement_sec, improvement_fraction = _best_improvement_vs_first(best, first_accepted)
    observed_search_time = config.llm_latency_sec + token_cost + sum(
        trial.cost.verified_deployment_time_sec for trial in trials if trial.status == "executed"
    )
    summary = PolicySearchSummary(
        case_id=case.case_id,
        profile_status="searched",
        trial_count=len(trials),
        executed_trial_count=sum(1 for trial in trials if trial.status == "executed"),
        accepted_trial_count=sum(1 for trial in trials if trial.accepted),
        provider_policy_candidate_count=len(provider_candidates),
        seed_candidate_count=len(seed_candidates),
        booster_refinement_candidate_count=len(unique_refinements[: config.refinement_budget]),
        best_candidate_id=best.candidate.candidate_id if best is not None else None,
        best_workflow_id=best.workflow.workflow_id if best is not None else None,
        best_solver=best.workflow.solver if best is not None else None,
        best_preconditioner=best.workflow.preconditioner if best is not None else None,
        best_options=dict(best.workflow.options) if best is not None else {},
        best_verified_deployment_time_sec=best.cost.verified_deployment_time_sec if best is not None else None,
        first_accepted_candidate_id=first_accepted.candidate.candidate_id if first_accepted is not None else None,
        first_accepted_workflow_id=first_accepted.workflow.workflow_id if first_accepted is not None else None,
        first_accepted_verified_deployment_time_sec=(
            first_accepted.cost.verified_deployment_time_sec if first_accepted is not None else None
        ),
        best_improvement_vs_first_accepted_sec=improvement_sec,
        best_improvement_vs_first_accepted_fraction=improvement_fraction,
        observed_search_time_sec=observed_search_time,
        online_time_to_solution_sec=_online_time_to_first_accepted(trials, config, token_cost),
        offline_tuning_plus_deploy_score_sec=(
            observed_search_time + best.cost.verified_deployment_time_sec if best is not None else None
        ),
        llm_latency_sec=config.llm_latency_sec,
        llm_total_tokens=config.llm_prompt_tokens + config.llm_completion_tokens,
        token_cost_equivalent_sec=token_cost,
        fail_closed_reason=None,
    )
    result = CostAwarePolicySearchResult(
        search_id=search_id,
        case_id=case.case_id,
        matrix_profile=profile,
        metadata=case.metadata,
        config=config,
        candidates=candidates + unique_refinements[: config.refinement_budget],
        trials=trials,
        summary=summary,
    )
    return result, _write_artifacts(output_dir, result) if output_dir is not None else None


def generate_provider_policy_candidates(
    policies: list[SolverPolicy | dict[str, Any]],
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    *,
    config: CostAwareSearchConfig | None = None,
) -> list[PolicySearchCandidate]:
    """Expand provider typed SolverPolicy objects into first-class search candidates."""
    config = config or CostAwareSearchConfig()
    candidates: list[PolicySearchCandidate] = []
    for policy_index, policy_payload in enumerate(policies):
        policy = SolverPolicy.model_validate(policy_payload)
        policy_hash = solver_policy_hash(policy)
        for action_index, action in enumerate(policy_actions(policy)):
            role = "primary" if action_index == 0 else f"fallback_{action_index}"
            candidates.append(
                _candidate_from_action(
                    normalize_solver_action(action),
                    source="provider_policy",
                    rationale=(
                        f"provider typed policy {policy_index} ({policy_hash}) {role}; "
                        f"{policy.rationale or 'no provider rationale'}"
                    ),
                    parent_candidate_id=None,
                )
            )
    return _dedupe_provider_candidates(candidates, metadata, profile, config)


def generate_seed_candidates(
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    *,
    config: CostAwareSearchConfig | None = None,
) -> list[PolicySearchCandidate]:
    """Generate A/B/C/D-style seed policies from public matrix facts and constraints."""
    config = config or CostAwareSearchConfig()
    actions: list[tuple[SolverActionSpec, str]] = []
    is_spd = profile.spd_confidence == "high"
    is_nonsymmetric = profile.symmetry_error is not None and profile.symmetry_error > 1e-8
    hard_scaled = bool(profile.scaling_severity is not None and profile.scaling_severity > 1e8)
    allow_direct = metadata.allow_direct is not False

    if is_spd:
        actions.extend(
            [
                (
                    SolverActionSpec(solver="cg", preconditioner="none", maxiter=1000),
                    "cheap SPD baseline",
                ),
                (
                    SolverActionSpec(solver="cg", preconditioner="pyamg_sa", maxiter=1000),
                    "AMG setup investment for SPD/elliptic evidence",
                ),
                (
                    SolverActionSpec(
                        solver="minres",
                        preconditioner="jacobi",
                        maxiter=1000,
                    ),
                    "symmetric Krylov alternative",
                ),
            ]
        )
    if is_nonsymmetric or not is_spd:
        actions.extend(
            [
                (
                    SolverActionSpec(solver="gmres", preconditioner="none", restart=50, maxiter=1000),
                    "cheap nonsymmetric baseline",
                ),
                (
                    SolverActionSpec(
                        solver="gmres",
                        preconditioner="ilu",
                        restart=50,
                        maxiter=1000,
                        scaling="row_column" if hard_scaled else "none",
                        preconditioner_options={"drop_tol": 1e-4, "fill_factor": 10.0, "permc_spec": "COLAMD"},
                    ),
                    "balanced GMRES+ILU policy",
                ),
                (
                    SolverActionSpec(
                        solver="lgmres",
                        preconditioner="ilu",
                        maxiter=1000,
                        scaling="row_column" if hard_scaled else "none",
                        preconditioner_options={"drop_tol": 1e-4, "fill_factor": 8.0, "permc_spec": "COLAMD"},
                    ),
                    "LGMRES variant for hard nonsymmetric cases",
                ),
                (
                    SolverActionSpec(
                        solver="fgmres",
                        preconditioner="pyamg_sa",
                        restart=40,
                        maxiter=1000,
                        scaling="row_column" if hard_scaled else "none",
                        preconditioner_options={
                            "amg_cycle": "V",
                            "amg_max_levels": 20,
                            "amg_max_coarse": 10,
                        },
                    ),
                    "flexible GMRES with AMG preconditioning for variable preconditioner behavior",
                ),
            ]
        )
    actions.extend(
        [
            (
                SolverActionSpec(
                    solver="gmres",
                    preconditioner="ilu",
                    restart=30,
                    maxiter=1000,
                    scaling="row_column" if hard_scaled else "none",
                    preconditioner_options={"drop_tol": 1e-2, "fill_factor": 2.0, "permc_spec": "COLAMD"},
                ),
                "low-memory light ILU probe",
            ),
            (
                SolverActionSpec(
                    solver="gmres",
                    preconditioner="ilu",
                    restart=80,
                    maxiter=1500,
                    scaling="row_column" if hard_scaled else "none",
                    preconditioner_options={"drop_tol": 1e-6, "fill_factor": 20.0, "permc_spec": "COLAMD"},
                ),
                "strong ILU probe for difficult convergence",
            ),
        ]
    )
    if allow_direct and config.include_direct_fallback:
        actions.append((SolverActionSpec(solver="direct", preconditioner="none", maxiter=None), "last-resort direct fallback"))

    candidates = [
        _candidate_from_action(action, source="seed", rationale=rationale, parent_candidate_id=None)
        for action, rationale in actions
    ]
    return _dedupe_and_rank_candidates(candidates, metadata, profile, config)


def generate_booster_refinements(
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    trials: list[PolicySearchTrial],
    *,
    config: CostAwareSearchConfig | None = None,
) -> list[PolicySearchCandidate]:
    """Generate one-step refinements from public execution feedback."""
    config = config or CostAwareSearchConfig()
    refinements: list[PolicySearchCandidate] = []
    for trial in trials:
        action = trial.candidate.action
        if trial.status != "executed":
            continue
        if action.solver in {"gmres", "fgmres", "lgmres", "bicgstab"} and action.preconditioner == "ilu":
            options = dict(action.preconditioner_options)
            drop_tol = float(options.get("drop_tol", 1e-4))
            fill_factor = float(options.get("fill_factor", 10.0))
            restart = int(action.restart or 50)
            if not trial.accepted:
                refinements.append(
                    _candidate_from_action(
                        action.model_copy(
                            update={
                                "restart": min(max(restart * 2, 20), 200),
                                "preconditioner_options": {
                                    **options,
                                    "drop_tol": max(drop_tol / 10.0, 1e-12),
                                    "fill_factor": min(fill_factor * 2.0, 50.0),
                                },
                            }
                        ),
                        source="booster_refinement",
                        parent_candidate_id=trial.candidate.candidate_id,
                        rationale="failure feedback: stronger ILU and larger Krylov subspace",
                    )
                )
                refinements.append(
                    _candidate_from_action(
                        SolverActionSpec(
                            solver="lgmres" if action.solver in {"gmres", "fgmres"} else "gmres",
                            preconditioner="ilu",
                            scaling=action.scaling,
                            maxiter=max(action.maxiter or 1000, 1500),
                            restart=min(max(restart, 50), 200) if action.solver != "lgmres" else None,
                            preconditioner_options=options,
                        ),
                        source="booster_refinement",
                        parent_candidate_id=trial.candidate.candidate_id,
                        rationale="failure feedback: switch GMRES/LGMRES family",
                    )
                )
            elif _memory_or_setup_heavy(trial, metadata):
                refinements.append(
                    _candidate_from_action(
                        action.model_copy(
                            update={
                                "restart": max(min(restart, 50), 10),
                                "preconditioner_options": {
                                    **options,
                                    "drop_tol": min(drop_tol * 10.0, 1.0),
                                    "fill_factor": max(fill_factor / 2.0, 1.0),
                                },
                            }
                        ),
                        source="booster_refinement",
                        parent_candidate_id=trial.candidate.candidate_id,
                        rationale="cost feedback: cheaper ILU to reduce setup/RAM",
                    )
                )
                refinements.append(
                    _candidate_from_action(
                        SolverActionSpec(
                            solver=action.solver,
                            preconditioner="none",
                            scaling=action.scaling,
                            restart=max(min(restart, 80), 20) if action.solver == "gmres" else None,
                            maxiter=action.maxiter,
                        ),
                        source="booster_refinement",
                        parent_candidate_id=trial.candidate.candidate_id,
                        rationale="cost feedback: no-preconditioner probe for setup-dominated case",
                    )
                )
        elif not trial.accepted and action.solver == "cg":
            refinements.append(
                _candidate_from_action(
                    SolverActionSpec(
                        solver="gmres",
                        preconditioner="ilu",
                        restart=50,
                        maxiter=1500,
                        preconditioner_options={"drop_tol": 1e-4, "fill_factor": 10.0, "permc_spec": "COLAMD"},
                    ),
                    source="booster_refinement",
                    parent_candidate_id=trial.candidate.candidate_id,
                    rationale="failure feedback: leave CG for robust nonsymmetric Krylov",
                )
            )
    return _dedupe_and_rank_candidates(refinements, metadata, profile, config)


def _merge_provider_and_seed_candidates(
    provider_candidates: list[PolicySearchCandidate],
    seed_candidates: list[PolicySearchCandidate],
) -> list[PolicySearchCandidate]:
    """Keep provider typed actions first, then add deterministic seeds not already covered."""
    merged: list[PolicySearchCandidate] = []
    seen: set[str] = set()
    for candidate in [*provider_candidates, *seed_candidates]:
        if candidate.candidate_id in seen:
            continue
        seen.add(candidate.candidate_id)
        merged.append(candidate)
    return merged


def estimate_multi_rhs_break_even(
    *,
    shared_setup_once_sec: float,
    shared_solve_total_sec: float,
    no_reuse_total_sec: float,
    rhs_count: int,
    shared_workflow_id: str,
    no_reuse_workflow_id: str,
) -> BreakEvenAnalysis:
    """Estimate RHS count where shared setup amortization becomes cheaper."""
    if rhs_count <= 0:
        raise ValueError("rhs_count must be positive")
    shared_solve_per_rhs = max(float(shared_solve_total_sec), 0.0) / rhs_count
    no_reuse_total_per_rhs = max(float(no_reuse_total_sec), 0.0) / rhs_count
    denominator = no_reuse_total_per_rhs - shared_solve_per_rhs
    if denominator <= 0.0:
        return BreakEvenAnalysis(
            shared_workflow_id=shared_workflow_id,
            no_reuse_workflow_id=no_reuse_workflow_id,
            shared_setup_once_sec=float(shared_setup_once_sec),
            shared_solve_per_rhs_sec=shared_solve_per_rhs,
            no_reuse_total_per_rhs_sec=no_reuse_total_per_rhs,
            break_even_rhs_count=None,
            interpretation="shared setup does not have a lower per-RHS post-setup cost in the observed data",
        )
    m_star = max(1, math.ceil(float(shared_setup_once_sec) / denominator))
    return BreakEvenAnalysis(
        shared_workflow_id=shared_workflow_id,
        no_reuse_workflow_id=no_reuse_workflow_id,
        shared_setup_once_sec=float(shared_setup_once_sec),
        shared_solve_per_rhs_sec=shared_solve_per_rhs,
        no_reuse_total_per_rhs_sec=no_reuse_total_per_rhs,
        break_even_rhs_count=m_star,
        interpretation=f"shared setup is expected to win once RHS count >= {m_star}",
    )


def _run_candidate(
    case: MatrixCase,
    profile: MatrixProfile,
    candidate: PolicySearchCandidate,
    config: CostAwareSearchConfig,
) -> PolicySearchTrial:
    workflow = action_to_workflow_spec(
        candidate.action,
        workflow_id=candidate.workflow_id,
        target_tolerance=config.target_tolerance,
        policy_scaling=candidate.action.scaling,
    )
    try:
        validate_workflow_spec(workflow)
    except InvalidWorkflowError as exc:
        return _rejected_trial(candidate, workflow, "rejected_by_policy_validation", str(exc))

    hard_violations = workflow_hard_constraint_violations(case.metadata, workflow)
    if hard_violations:
        return _rejected_trial(candidate, workflow, "rejected_by_user_constraints", ";".join(hard_violations))

    policy_validation = validate_policy_workflow(workflow, profile=profile, metadata=case.metadata)
    if not policy_validation.accepted:
        return _rejected_trial(
            candidate,
            workflow,
            "rejected_by_policy_validation",
            ";".join(issue.code for issue in policy_validation.errors),
            policy_validation_events=[policy_validation_event(policy_validation)],
        )

    run = execute_scipy_workflow(case, workflow)
    validation = validate_solution(case, workflow, run.x, run.trace, profile)
    failure = classify_failure(run.trace, validation)
    return _executed_trial(
        candidate=candidate,
        workflow=workflow,
        trace=run.trace,
        validation=validation,
        failure=failure,
        config=config,
        policy_validation_events=[policy_validation_event(policy_validation)],
    )


def _executed_trial(
    *,
    candidate: PolicySearchCandidate,
    workflow: WorkflowSpec,
    trace: ExecutionTrace,
    validation: ValidationResult,
    failure: FailureLabel,
    config: CostAwareSearchConfig,
    policy_validation_events: list[dict[str, Any]],
) -> PolicySearchTrial:
    preprocess = float(trace.preprocess_time_sec or 0.0)
    setup = float(trace.setup_time_sec or 0.0)
    solve = float(trace.solve_time_sec or 0.0)
    verify = float(trace.verify_time_sec or 0.0)
    deployment = preprocess + setup + solve
    verified_deployment = deployment + verify
    memory_bytes = trace.memory_estimate_bytes
    weighted_memory = _memory_weight_sec(memory_bytes, config)
    token_cost = _token_cost_equivalent_sec(config)
    cost = PolicyCostBreakdown(
        preprocess_time_sec=preprocess,
        setup_time_sec=setup,
        solve_time_sec=solve,
        verify_time_sec=verify,
        deployment_solver_time_sec=deployment,
        verified_deployment_time_sec=verified_deployment,
        memory_estimate_bytes=memory_bytes,
        factor_nnz=trace.factor_nnz,
        fill_ratio=trace.fill_ratio,
        token_cost_equivalent_sec=token_cost,
        weighted_memory_cost_sec=weighted_memory,
        weighted_candidate_score_sec=verified_deployment + weighted_memory,
    )
    return PolicySearchTrial(
        candidate=candidate,
        workflow=workflow,
        status="executed",
        accepted=validation.accepted,
        validation_reasons=list(validation.reasons),
        failure_label=failure.primary_failure,
        true_relative_residual=trace.true_relative_residual,
        residual_ratio_to_target=trace.residual_ratio_to_target,
        iterations=trace.iterations,
        policy_validation_events=policy_validation_events,
        cost=cost,
    )


def _rejected_trial(
    candidate: PolicySearchCandidate,
    workflow: WorkflowSpec,
    status: TrialStatus,
    reason: str,
    *,
    policy_validation_events: list[dict[str, Any]] | None = None,
) -> PolicySearchTrial:
    return PolicySearchTrial(
        candidate=candidate,
        workflow=workflow,
        status=status,
        accepted=False,
        validation_reasons=[reason],
        failure_label=status,
        policy_validation_events=policy_validation_events or [],
    )


def _candidate_from_action(
    action: SolverActionSpec,
    *,
    source: CandidateSource,
    rationale: str,
    parent_candidate_id: str | None,
) -> PolicySearchCandidate:
    normalized = _normalize_action_for_id(action)
    suffix = _short_action_id(normalized)
    workflow_id = f"cost_search_{normalized.solver}_{normalized.preconditioner}_{suffix}"
    return PolicySearchCandidate(
        candidate_id=workflow_id,
        source=source,
        action=normalized,
        workflow_id=workflow_id,
        parent_candidate_id=parent_candidate_id,
        rationale=rationale,
    )


def _normalize_action_for_id(action: SolverActionSpec) -> SolverActionSpec:
    options = dict(action.preconditioner_options)
    if action.preconditioner != "ilu":
        options = {key: value for key, value in options.items() if not key.startswith("ilu_")}
    if action.solver != "gmres":
        action = action.model_copy(update={"restart": None})
    return action.model_copy(update={"preconditioner_options": options})


def _short_action_id(action: SolverActionSpec) -> str:
    payload = action.model_dump(mode="json")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    import hashlib

    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]


def _dedupe_and_rank_candidates(
    candidates: list[PolicySearchCandidate],
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    config: CostAwareSearchConfig,
) -> list[PolicySearchCandidate]:
    seen: set[str] = set()
    unique: list[PolicySearchCandidate] = []
    for candidate in candidates:
        if candidate.candidate_id in seen:
            continue
        seen.add(candidate.candidate_id)
        unique.append(candidate)
    unique.sort(key=lambda candidate: (_candidate_priority(candidate, metadata, profile, config), candidate.candidate_id))
    return unique


def _dedupe_provider_candidates(
    candidates: list[PolicySearchCandidate],
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    config: CostAwareSearchConfig,
) -> list[PolicySearchCandidate]:
    """Deduplicate provider actions while preserving provider primary/fallback order."""
    del metadata, profile, config
    seen: set[str] = set()
    unique: list[PolicySearchCandidate] = []
    for candidate in candidates:
        if candidate.candidate_id in seen:
            continue
        seen.add(candidate.candidate_id)
        unique.append(candidate)
    return unique


def _candidate_priority(
    candidate: PolicySearchCandidate,
    metadata: ProblemMetadata,
    profile: MatrixProfile,
    config: CostAwareSearchConfig,
) -> float:
    action = candidate.action
    score = 100.0
    if action.solver == "direct":
        score += 500.0 if config.prefer_direct_last else 40.0
        if metadata.allow_direct is False:
            score += 1000.0
    if action.preconditioner == "none":
        score -= 10.0
    if action.preconditioner == "jacobi":
        score += 80.0 if (profile.zero_diagonal_count or 0) > 0 else -5.0
    if action.preconditioner == "ilu":
        score -= 20.0
        fill = float(action.preconditioner_options.get("fill_factor", 10.0))
        drop = float(action.preconditioner_options.get("drop_tol", 1e-4))
        score += max(fill - 10.0, 0.0) * 1.5
        score += -math.log10(max(drop, 1e-12)) * 0.8
    if action.preconditioner == "pyamg_sa":
        score -= 35.0 if profile.spd_confidence == "high" else 20.0
    if action.solver == "cg":
        score -= 30.0 if profile.spd_confidence == "high" else 100.0
    if action.solver in {"gmres", "fgmres", "lgmres"}:
        score -= 10.0
    if metadata.memory_limit_bytes is not None and metadata.memory_limit_bytes <= 500_000:
        if action.preconditioner in {"ilu", "pyamg_sa"}:
            score += 30.0
    return score


def _best_accepted_trial(trials: list[PolicySearchTrial]) -> PolicySearchTrial | None:
    accepted = [trial for trial in trials if trial.accepted]
    if not accepted:
        return None
    accepted.sort(
        key=lambda trial: (
            trial.cost.weighted_candidate_score_sec,
            trial.cost.verified_deployment_time_sec,
            trial.workflow.workflow_id,
        )
    )
    return accepted[0]


def _first_accepted_trial(trials: list[PolicySearchTrial]) -> PolicySearchTrial | None:
    """Return the first candidate that passed deterministic validation."""
    for trial in trials:
        if trial.accepted:
            return trial
    return None


def _best_improvement_vs_first(
    best: PolicySearchTrial | None,
    first_accepted: PolicySearchTrial | None,
) -> tuple[float | None, float | None]:
    """Return cost saved by search after the first validated success."""
    if best is None or first_accepted is None:
        return None, None
    first_cost = first_accepted.cost.verified_deployment_time_sec
    best_cost = best.cost.verified_deployment_time_sec
    saved = max(first_cost - best_cost, 0.0)
    fraction = saved / first_cost if first_cost > 0.0 else None
    return saved, fraction


def _online_time_to_first_accepted(
    trials: list[PolicySearchTrial],
    config: CostAwareSearchConfig,
    token_cost: float,
) -> float | None:
    total = config.llm_latency_sec + token_cost
    for trial in trials:
        if trial.status == "executed":
            total += trial.cost.verified_deployment_time_sec
        if trial.accepted:
            return total
    return None


def _memory_or_setup_heavy(trial: PolicySearchTrial, metadata: ProblemMetadata) -> bool:
    if metadata.memory_limit_bytes is not None and trial.cost.memory_estimate_bytes is not None:
        if trial.cost.memory_estimate_bytes > metadata.memory_limit_bytes:
            return True
    deployment = max(trial.cost.deployment_solver_time_sec, 1e-15)
    return trial.cost.setup_time_sec / deployment > 0.5


def _token_cost_equivalent_sec(config: CostAwareSearchConfig) -> float:
    tokens = config.llm_prompt_tokens + config.llm_completion_tokens
    return (tokens / 1000.0) * config.token_cost_weight_sec_per_1k_tokens


def _memory_weight_sec(memory_bytes: int | None, config: CostAwareSearchConfig) -> float:
    if memory_bytes is None:
        return 0.0
    return (memory_bytes / 1_000_000.0) * config.memory_cost_weight_sec_per_mb


def _early_fail_closed_reason(profile: MatrixProfile) -> str | None:
    if profile.structural_rhs_compatibility_status == "inconsistent":
        return "structural_zero_row_nonzero_rhs_inconsistent"
    if profile.rhs_compatibility_status == "inconsistent":
        return "linear_system_inconsistent_no_exact_solution"
    return None


def _write_artifacts(output_dir: Path, result: CostAwarePolicySearchResult) -> CostAwareSearchArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "cost_aware_search_summary.json"
    trials_json = output_dir / "cost_aware_search_trials.json"
    trials_csv = output_dir / "cost_aware_search_trials.csv"
    search_tree_json = output_dir / "cost_aware_search_tree.json"
    search_tree_md = output_dir / "cost_aware_search_tree.md"
    report_md = output_dir / "cost_aware_search_report.md"
    summary_json.write_text(json.dumps(result.summary.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    trials_payload = [trial.model_dump(mode="json") for trial in result.trials]
    trials_json.write_text(json.dumps(trials_payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_trials_csv(trials_csv, result.trials)
    search_tree_payload = _search_tree_payload(result)
    search_tree_json.write_text(json.dumps(search_tree_payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_search_tree_md(search_tree_md, search_tree_payload)
    _write_report(report_md, result)
    return CostAwareSearchArtifacts(
        search_id=result.search_id,
        output_dir=str(output_dir),
        summary_json=str(summary_json),
        trials_json=str(trials_json),
        trials_csv=str(trials_csv),
        search_tree_json=str(search_tree_json),
        search_tree_md=str(search_tree_md),
        report_md=str(report_md),
    )


def _write_trials_csv(path: Path, trials: list[PolicySearchTrial]) -> None:
    fieldnames = [
        "candidate_id",
        "source",
        "parent_candidate_id",
        "workflow_id",
        "solver",
        "preconditioner",
        "options",
        "status",
        "accepted",
        "failure_label",
        "true_relative_residual",
        "verified_deployment_time_sec",
        "setup_time_sec",
        "solve_time_sec",
        "verify_time_sec",
        "memory_estimate_bytes",
        "factor_nnz",
        "fill_ratio",
        "rationale",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for trial in trials:
            writer.writerow(
                {
                    "candidate_id": trial.candidate.candidate_id,
                    "source": trial.candidate.source,
                    "parent_candidate_id": trial.candidate.parent_candidate_id,
                    "workflow_id": trial.workflow.workflow_id,
                    "solver": trial.workflow.solver,
                    "preconditioner": trial.workflow.preconditioner,
                    "options": json.dumps(trial.workflow.options, sort_keys=True),
                    "status": trial.status,
                    "accepted": trial.accepted,
                    "failure_label": trial.failure_label,
                    "true_relative_residual": trial.true_relative_residual,
                    "verified_deployment_time_sec": trial.cost.verified_deployment_time_sec,
                    "setup_time_sec": trial.cost.setup_time_sec,
                    "solve_time_sec": trial.cost.solve_time_sec,
                    "verify_time_sec": trial.cost.verify_time_sec,
                    "memory_estimate_bytes": trial.cost.memory_estimate_bytes,
                    "factor_nnz": trial.cost.factor_nnz,
                    "fill_ratio": trial.cost.fill_ratio,
                    "rationale": trial.candidate.rationale,
                }
            )


def _write_report(path: Path, result: CostAwarePolicySearchResult) -> None:
    summary = result.summary
    tree_payload = _search_tree_payload(result)
    lines = [
        "# V3 Cost-Aware Policy Search",
        "",
        f"- Search id: `{result.search_id}`",
        f"- Case: `{result.case_id}`",
        f"- Profile status: `{summary.profile_status}`",
        f"- Trials: {summary.trial_count}",
        f"- Executed trials: {summary.executed_trial_count}",
        f"- Accepted trials: {summary.accepted_trial_count}",
        f"- Provider policy candidates: {summary.provider_policy_candidate_count}",
        f"- Deterministic seed candidates: {summary.seed_candidate_count}",
        f"- Booster refinement candidates: {summary.booster_refinement_candidate_count}",
        f"- Best workflow: `{summary.best_workflow_id}`",
        f"- Best solver/preconditioner: `{summary.best_solver}` / `{summary.best_preconditioner}`",
        f"- Best verified deployment sec: {summary.best_verified_deployment_time_sec}",
        f"- First accepted workflow: `{summary.first_accepted_workflow_id}`",
        f"- First accepted verified deployment sec: {summary.first_accepted_verified_deployment_time_sec}",
        f"- Best improvement vs first accepted sec: {summary.best_improvement_vs_first_accepted_sec}",
        f"- Best improvement vs first accepted fraction: {summary.best_improvement_vs_first_accepted_fraction}",
        f"- Observed search sec: {summary.observed_search_time_sec}",
        f"- Online time-to-solution sec: {summary.online_time_to_solution_sec}",
        f"- Offline tuning + deploy score sec: {summary.offline_tuning_plus_deploy_score_sec}",
        f"- LLM latency sec: {summary.llm_latency_sec}",
        f"- LLM total tokens: {summary.llm_total_tokens}",
        "",
        "## Search Tree Summary",
        "",
        f"- Root candidate count: {tree_payload['summary']['root_candidate_count']}",
        f"- Provider root count: {tree_payload['summary']['provider_root_count']}",
        f"- Seed root count: {tree_payload['summary']['seed_root_count']}",
        f"- Booster child count: {tree_payload['summary']['booster_child_count']}",
        f"- Booster accepted child count: {tree_payload['summary']['booster_accepted_child_count']}",
        f"- Best candidate depth: {tree_payload['summary']['best_candidate_depth']}",
        f"- Best candidate source: {tree_payload['summary']['best_candidate_source']}",
        f"- Best candidate lineage: `{ ' -> '.join(tree_payload['summary']['best_candidate_lineage']) }`",
        "",
        "## Candidate Trials",
        "",
        "| candidate | source | solver | preconditioner | accepted | cost sec | setup | solve | verify | residual | failure | rationale |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for trial in result.trials:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{trial.candidate.candidate_id}`",
                    trial.candidate.source,
                    f"`{trial.workflow.solver}`",
                    f"`{trial.workflow.preconditioner}`",
                    str(trial.accepted),
                    f"{trial.cost.verified_deployment_time_sec:.6g}",
                    f"{trial.cost.setup_time_sec:.6g}",
                    f"{trial.cost.solve_time_sec:.6g}",
                    f"{trial.cost.verify_time_sec:.6g}",
                    "" if trial.true_relative_residual is None else f"{trial.true_relative_residual:.6g}",
                    trial.failure_label or "",
                    trial.candidate.rationale.replace("|", "/"),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _search_tree_payload(result: CostAwarePolicySearchResult) -> dict[str, Any]:
    trial_by_id = {trial.candidate.candidate_id: trial for trial in result.trials}
    children: dict[str, list[str]] = {}
    for trial in result.trials:
        parent = trial.candidate.parent_candidate_id
        if parent is not None:
            children.setdefault(parent, []).append(trial.candidate.candidate_id)
    first_accepted = _first_accepted_trial(result.trials)
    first_accepted_cost = first_accepted.cost.verified_deployment_time_sec if first_accepted is not None else None
    nodes: list[dict[str, Any]] = []
    for index, trial in enumerate(result.trials):
        parent_trial = trial_by_id.get(trial.candidate.parent_candidate_id or "")
        parent_cost = parent_trial.cost.verified_deployment_time_sec if parent_trial is not None else None
        cost = trial.cost.verified_deployment_time_sec
        nodes.append(
            {
                "candidate_id": trial.candidate.candidate_id,
                "workflow_id": trial.workflow.workflow_id,
                "source": trial.candidate.source,
                "parent_candidate_id": trial.candidate.parent_candidate_id,
                "children": sorted(children.get(trial.candidate.candidate_id, [])),
                "depth": _candidate_depth(trial.candidate.candidate_id, trial_by_id),
                "execution_order": index,
                "solver": trial.workflow.solver,
                "preconditioner": trial.workflow.preconditioner,
                "options": dict(trial.workflow.options),
                "status": trial.status,
                "accepted": trial.accepted,
                "failure_label": trial.failure_label,
                "true_relative_residual": trial.true_relative_residual,
                "verified_deployment_time_sec": cost,
                "weighted_candidate_score_sec": trial.cost.weighted_candidate_score_sec,
                "memory_estimate_bytes": trial.cost.memory_estimate_bytes,
                "factor_nnz": trial.cost.factor_nnz,
                "fill_ratio": trial.cost.fill_ratio,
                "improvement_vs_parent_sec": (
                    max(parent_cost - cost, 0.0) if parent_cost is not None and cost is not None else None
                ),
                "improvement_vs_first_accepted_sec": (
                    max(first_accepted_cost - cost, 0.0)
                    if first_accepted_cost is not None and cost is not None and trial.accepted
                    else None
                ),
                "is_first_accepted": (
                    first_accepted is not None and trial.candidate.candidate_id == first_accepted.candidate.candidate_id
                ),
                "is_best": trial.candidate.candidate_id == result.summary.best_candidate_id,
                "rationale": trial.candidate.rationale,
            }
        )
    roots = [node for node in nodes if node["parent_candidate_id"] is None]
    booster_nodes = [node for node in nodes if node["source"] == "booster_refinement"]
    best_lineage = _candidate_lineage(result.summary.best_candidate_id, trial_by_id)
    return {
        "search_id": result.search_id,
        "case_id": result.case_id,
        "summary": {
            "trial_count": len(result.trials),
            "root_candidate_count": len(roots),
            "provider_root_count": sum(1 for node in roots if node["source"] == "provider_policy"),
            "seed_root_count": sum(1 for node in roots if node["source"] == "seed"),
            "booster_child_count": len(booster_nodes),
            "booster_accepted_child_count": sum(1 for node in booster_nodes if node["accepted"]),
            "best_candidate_id": result.summary.best_candidate_id,
            "best_candidate_source": _candidate_source(result.summary.best_candidate_id, trial_by_id),
            "best_candidate_depth": _candidate_depth(result.summary.best_candidate_id, trial_by_id),
            "best_candidate_lineage": best_lineage,
            "best_improvement_vs_first_accepted_sec": result.summary.best_improvement_vs_first_accepted_sec,
            "best_improvement_vs_first_accepted_fraction": result.summary.best_improvement_vs_first_accepted_fraction,
        },
        "nodes": nodes,
    }


def _write_search_tree_md(path: Path, payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    lines = [
        "# V3 Cost-Aware Search Tree",
        "",
        f"- Search id: `{payload['search_id']}`",
        f"- Case: `{payload['case_id']}`",
        f"- Root candidates: {summary['root_candidate_count']}",
        f"- Provider roots: {summary['provider_root_count']}",
        f"- Seed roots: {summary['seed_root_count']}",
        f"- Booster children: {summary['booster_child_count']}",
        f"- Booster accepted children: {summary['booster_accepted_child_count']}",
        f"- Best candidate: `{summary['best_candidate_id']}`",
        f"- Best source/depth: `{summary['best_candidate_source']}` / {summary['best_candidate_depth']}",
        f"- Best lineage: `{ ' -> '.join(summary['best_candidate_lineage']) }`",
        f"- Best improvement vs first accepted sec: {summary['best_improvement_vs_first_accepted_sec']}",
        "",
        "## Nodes",
        "",
        "| depth | candidate | parent | source | solver | prec | accepted | cost sec | improve parent | improve first | failure | rationale |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for node in payload["nodes"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(node["depth"]),
                    f"`{node['candidate_id']}`",
                    f"`{node['parent_candidate_id']}`" if node["parent_candidate_id"] else "",
                    node["source"],
                    f"`{node['solver']}`",
                    f"`{node['preconditioner']}`",
                    str(node["accepted"]),
                    _fmt_optional(node["verified_deployment_time_sec"]),
                    _fmt_optional(node["improvement_vs_parent_sec"]),
                    _fmt_optional(node["improvement_vs_first_accepted_sec"]),
                    node["failure_label"] or "",
                    str(node["rationale"]).replace("|", "/"),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate_depth(candidate_id: str | None, trial_by_id: dict[str, PolicySearchTrial]) -> int | None:
    if candidate_id is None or candidate_id not in trial_by_id:
        return None
    depth = 0
    current = trial_by_id[candidate_id]
    seen = {candidate_id}
    while current.candidate.parent_candidate_id is not None:
        parent = current.candidate.parent_candidate_id
        if parent in seen or parent not in trial_by_id:
            break
        seen.add(parent)
        depth += 1
        current = trial_by_id[parent]
    return depth


def _candidate_lineage(candidate_id: str | None, trial_by_id: dict[str, PolicySearchTrial]) -> list[str]:
    if candidate_id is None or candidate_id not in trial_by_id:
        return []
    lineage = [candidate_id]
    current = trial_by_id[candidate_id]
    seen = {candidate_id}
    while current.candidate.parent_candidate_id is not None:
        parent = current.candidate.parent_candidate_id
        if parent in seen or parent not in trial_by_id:
            break
        lineage.append(parent)
        seen.add(parent)
        current = trial_by_id[parent]
    return list(reversed(lineage))


def _candidate_source(candidate_id: str | None, trial_by_id: dict[str, PolicySearchTrial]) -> str | None:
    if candidate_id is None or candidate_id not in trial_by_id:
        return None
    return trial_by_id[candidate_id].candidate.source


def _fmt_optional(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.6g}"
    except Exception:
        return str(value)

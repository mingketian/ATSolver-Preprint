"""Typed schemas for the frozen paper protocol and its conservation ledgers."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.projection_contract import (
    PUBLIC_CARD_PROJECTION_SCHEMA_SHA256,
    PUBLIC_CARD_SCHEMA_VERSION,
)
from agentic_solver.formal_protocol.failure_taxonomy import (
    FailureCategory,
    execution_failure_category,
    proposal_failure_category,
)
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.schemas import StrictModel, WorkflowSpec

Regime = Literal["S", "M", "Q"]
ResearchQuestion = Literal["RQ1", "RQ2_F2", "RQ3_M", "RQ3_Q", "RQ4"]
FeedbackArm = Literal["none", "scalar", "structured", "placebo_structured"]
HistoryVisibility = Literal["none", "state_only", "scalar", "structured"]
StopPolicy = Literal["terminal", "independent_abstention", "trusted_admissibility"]
FormalAgentRole = Literal[
    "matrix_analysis",
    "recommendation",
    "execution",
    "diagnosis",
    "fixing",
    "evaluation_reflection",
]
FormalAgentEventType = Literal["invoked", "completed", "handoff"]
RQ1ArmId = Literal[
    "one_shot",
    "independent_best_of_n",
    "state_only_sequential",
    "scalar_sequential",
    "structured_free_parent",
    "best_of_n_seeded_atsolver",
    "package_default",
    "scipy_sparse_direct_default",
    "fixed_gmres_no_pc",
    "expert_rules",
    "random_legal_search",
    "anchored_independent_best_of_n",
    "anchored_state_only_sequential",
    "anchored_structured",
    # C2 input channels. They run the same policy over the same numeric card and
    # differ only in which rendered panels are attached, so they are arms of one
    # comparison rather than different systems.
    "channel_C",
    "channel_D",
    "channel_E",
    "channel_G",
    # C3 resource-sweep arms. fixed_expert and single_call are the references the
    # adapting controller is read against; scripted_ilu_k runs no model at all.
    "fixed_expert",
    "single_call",
    "full",
    "scripted_ilu_k",
    # C4 retrieval arms. static_text is the control that separates a retrieval
    # benefit from a longer prompt.
    "no_rag",
    "knowledge",
    "knowledge_experience",
    "static_text",
    "knowledge_static_experience_control",
    # RQ2 fixed-parent projections. The placebo is schema- and token-matched but
    # permuted from a different parent.
    "no_outcome",
    "scalar_feedback",
    "structured_feedback",
    "placebo_structured",
]

DEFAULT_RQ1_ARMS: tuple[RQ1ArmId, ...] = (
    "package_default",
    "expert_rules",
    "random_legal_search",
    "one_shot",
    "fixed_gmres_no_pc",
    "independent_best_of_n",
    "state_only_sequential",
    "structured_free_parent",
)
TerminalOutcome = Literal[
    "accepted",
    "not_applicable",
    "stopped",
    "proposal_invalid",
    "proposal_illegal",
    "proposal_duplicate",
    "proposal_unaffordable",
    "execution_failed",
    "verification_failed",
    "budget_exhausted",
    "provider_failed",
    "workload_deadline_exceeded",
]
GateStatus = Literal["pass", "fail", "not_applicable"]


class CapabilityRecord(StrictModel):
    """Public, contract-bound numerical capability record H."""

    precision: Literal["float32", "float64"] = "float64"
    matrix_representation: Literal["assembled_sparse", "matrix_free"] = "assembled_sparse"
    hardware_class: Literal["cpu", "gpu", "hybrid"] = "cpu"
    logical_cpu_count: int | None = Field(default=None, ge=1)
    accelerator_count: int = Field(default=0, ge=0)
    available_components: list[str] = Field(default_factory=list)
    backend_versions: dict[str, str] = Field(default_factory=dict)
    environment_fingerprint_sha256: str | None = None


class WorkloadContract(StrictModel):
    """Frozen S/R/H/B contract from the paper problem setting."""

    contract_id: str
    execution_platform: Literal["scipy_legacy_v1", "autopcg_native_v1"] = (
        "scipy_legacy_v1"
    )
    regime: Regime
    system_count: int = Field(ge=1)
    rhs_count: int = Field(ge=1)
    target_tolerance: float = Field(gt=0.0)
    coverage_threshold: float = Field(ge=0.0, le=1.0)
    coverage_weights: list[float] | None = None
    missing_result_rule: Literal["failure", "exclude_with_reason"] = "failure"
    admissible_solvers: list[str] = Field(min_length=1)
    admissible_preconditioners: list[str] = Field(min_length=1)
    available_backends: list[str] = Field(min_length=1)
    peak_memory_bytes: int | None = Field(default=None, gt=0)
    per_action_timeout_sec: float | None = Field(default=None, gt=0.0)
    workload_deadline_sec: float | None = Field(default=None, gt=0.0)
    workload_deadline_scope: Literal[
        "end_to_end_orchestration", "trusted_numerical_worker"
    ] = "end_to_end_orchestration"
    proposal_budget: int = Field(ge=1)
    trusted_execution_budget: int = Field(ge=1)
    provider_cost_budget_usd: float | None = Field(default=None, ge=0.0)
    allow_direct: bool = True
    capability_record: CapabilityRecord = Field(default_factory=CapabilityRecord)
    incumbent_min_absolute_improvement_sec: float = Field(default=0.0, ge=0.0)
    incumbent_min_relative_improvement: float = Field(default=0.0, ge=0.0, lt=1.0)
    memory_contract_scope: Literal[
        "process_peak_rss",
        "incremental_numerical_rss",
        "estimated_numerical_bytes",
        "workload_retained_rss",
    ] = "process_peak_rss"
    time_contract_scope: Literal["fresh_action_worker_wall", "numerical_lifecycle"] = (
        "fresh_action_worker_wall"
    )
    action_worker_startup_timeout_sec: float = Field(default=30.0, gt=0.0)
    deployment_repetitions: int = Field(default=1, ge=1)
    search_stopping_rule: Literal["fixed_horizon", "estimated_amortized_cost"] = (
        "fixed_horizon"
    )
    next_provider_overhead_estimate_sec: float = Field(default=0.0, ge=0.0)
    next_execution_overhead_estimate_sec: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_regime_shape(self) -> "WorkloadContract":
        if self.regime == "S" and (self.system_count != 1 or self.rhs_count != 1):
            raise ValueError("Regime S requires exactly one system and one RHS")
        if self.regime == "M" and (self.system_count != 1 or self.rhs_count < 2):
            raise ValueError("Regime M requires one matrix system and at least two RHS vectors")
        if self.regime == "Q" and self.system_count < 2:
            raise ValueError("Regime Q requires a related sequence of at least two systems")
        expected_members = self.system_count * self.rhs_count
        if self.coverage_weights is not None:
            if len(self.coverage_weights) != expected_members:
                raise ValueError(
                    "coverage_weights must align with flattened (system, RHS) members"
                )
            if any(not math.isfinite(value) or value < 0.0 for value in self.coverage_weights):
                raise ValueError("coverage_weights must be finite and nonnegative")
            if sum(self.coverage_weights) <= 0.0:
                raise ValueError("coverage_weights must have a positive total")
        return self


class SeededRepairProtocol(StrictModel):
    """Frozen independent-seed plus shared-continuation budget per workload unit.

    ``frontier_width * repairs_per_branch`` declares the number of paid
    continuation slots.  It does not reserve a slot for a particular branch;
    the shared sequential controller chooses every continuation action from
    all trusted current-unit evidence.
    """

    initial_width: int = Field(ge=1)
    frontier_width: int = Field(ge=1)
    repairs_per_branch: int = Field(ge=1)
    selection_rule: Literal[
        "verified_feasibility_coverage_residual_cost_v1"
    ] = "verified_feasibility_coverage_residual_cost_v1"
    diversity_rule: Literal[
        "distinct_solver_preconditioner_then_fill_v1"
    ] = "distinct_solver_preconditioner_then_fill_v1"
    scheduling_rule: Literal[
        "shared_sequential_full_history_v1",
        "depth_major_round_robin_v1",
    ] = "shared_sequential_full_history_v1"

    @model_validator(mode="after")
    def validate_frontier(self) -> "SeededRepairProtocol":
        if self.frontier_width > self.initial_width:
            raise ValueError("seeded repair frontier_width cannot exceed initial_width")
        return self

    @property
    def proposals_per_unit(self) -> int:
        return self.initial_width + self.continuation_slots

    @property
    def continuation_slots(self) -> int:
        return self.frontier_width * self.repairs_per_branch


class LegacySingleTuneFunnelProtocol(StrictModel):
    """Audit-only schema for superseded funnel plans.

    The runtime intentionally refuses to execute this protocol. Keeping the
    schema allows historical frozen plans to remain parseable without silently
    changing their recorded search semantics.
    """

    max_repeat_candidates: int = Field(default=2, ge=1)
    max_repairs: int = Field(default=1, ge=0)
    max_repairs_per_candidate: int = Field(default=1, ge=1)
    tune_calls: Literal[1] = 1
    q_repair_budget: int = Field(default=4, ge=0)
    q_tune_calls: Literal[0] = 0
    selection_rule: Literal["verified_lowest_numerical_cost_v1"] = (
        "verified_lowest_numerical_cost_v1"
    )
    repair_transition_rule: Literal[
        "same_backend_solver_preconditioner_v1"
    ] = "same_backend_solver_preconditioner_v1"
    tune_transition_rule: Literal[
        "same_backend_solver_preconditioner_and_lifecycle_v1"
    ] = "same_backend_solver_preconditioner_and_lifecycle_v1"


class SequentialATSolverProtocol(StrictModel):
    """Frozen shared ATSolver controller policy for S, M, and Q.

    The workload contract owns the proposal and execution budgets. This policy
    never partitions those slots into hard-coded roots, repairs, or tuning
    calls; every charged decision is conditioned on the current trusted state.
    """

    schema_version: Literal["atsolver-sequential-policy-v1"] = (
        "atsolver-sequential-policy-v1"
    )
    controller_rule: Literal[
        "one_typed_decision_per_charged_slot_v1"
    ] = "one_typed_decision_per_charged_slot_v1"
    history_rule: Literal[
        "all_trusted_current_unit_history_v1"
    ] = "all_trusted_current_unit_history_v1"
    failure_transition_rule: Literal[
        "diagnosis_grounded_local_or_global_revision_v1"
    ] = "diagnosis_grounded_local_or_global_revision_v1"
    accepted_transition_rule: Literal[
        "stop_or_verified_cost_refinement_v1"
    ] = "stop_or_verified_cost_refinement_v1"
    q_transition_rule: Literal[
        "verified_commit_then_next_position_v1"
    ] = "verified_commit_then_next_position_v1"
    selection_rule: Literal[
        "verified_lowest_deployment_cost_within_contract_v1"
    ] = "verified_lowest_deployment_cost_within_contract_v1"


class ProvenanceBlock(StrictModel):
    """Immutable source and split metadata for one workload member."""

    workload_id: str
    source_kind: Literal["generated", "suite_sparse", "matrix_market", "application", "other"]
    source_uri: str | None = None
    license_id: str | None = None
    matrix_sha256: str
    rhs_generator_sha256: str
    split: Literal["development", "experience_corpus", "formal_evaluation"]
    family_id: str
    exposure_notes: list[str] = Field(default_factory=list)


class ArmSpec(StrictModel):
    """One frozen experimental arm with visibility and accounting rules."""

    arm_id: str
    research_question: ResearchQuestion
    controller: str
    horizon: int = Field(ge=1)
    feedback_arm: FeedbackArm | None = None
    parent_selection: Literal["fixed", "free", "not_applicable"] = "not_applicable"
    retrieval_condition: Literal["off", "random_irrelevant", "compatible", "not_applicable"] = "not_applicable"
    history_visibility: HistoryVisibility = "none"
    stopping_rule: Literal[
        "first_accepted", "fixed_horizon", "estimated_amortized_cost"
    ] = "first_accepted"
    public_budget_state: Literal["dynamic", "fixed_initial"] = "dynamic"
    comparison_budget_class: str = "unspecified"
    visible_fields: list[str] = Field(default_factory=list)
    hidden_fields: list[str] = Field(default_factory=list)
    model_id: str | None = None
    temperature: float | None = None
    seed: int


class ProposalCharge(StrictModel):
    proposal_index: int = Field(ge=0)
    policy_sha256: str
    proposed_action_sha256s: list[str] = Field(min_length=1)
    parse_status: Literal["valid", "malformed", "not_received"]
    legality_status: Literal["legal", "illegal", "not_checked"]
    legality_reason: str | None = None
    duplicate: bool = False
    affordable: bool | None = None
    provider_latency_sec: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    provider_cost_usd: float = Field(default=0.0, ge=0.0)
    provider_cost_known: bool = False
    provider_trace_present: bool = False
    provider_status: str | None = None
    provider_name: str | None = None
    provider_model: str | None = None
    proposal_origin: Literal[
        "live_provider", "deterministic_anchor", "deterministic_control", "scripted", "unknown"
    ] = "unknown"
    search_phase: Literal[
        "independent_seed",
        "branch_repair",
        "seeded_continuation",
        "sequential_initial",
        "sequential_position_initial",
        "sequential_position_cost_refinement",
        "sequential_revision",
        "sequential_cost_refinement",
        "funnel_repeat",
        "funnel_repair",
        "funnel_recovery",
        "funnel_tune_once",
        "not_applicable",
    ] = (
        "not_applicable"
    )
    search_branch_rank: int | None = Field(default=None, ge=0)
    search_depth: int | None = Field(default=None, ge=1)
    sequence_position: int | None = Field(default=None, ge=0)
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256
    terminal_outcome: Literal[
        "authorized",
        "stop",
        "malformed",
        "illegal",
        "duplicate",
        "unaffordable",
        "provider_failed",
        "execution_budget_exhausted",
    ]
    failure_category: FailureCategory | None = None

    @model_validator(mode="after")
    def bind_failure_category(self) -> "ProposalCharge":
        expected = proposal_failure_category(self.terminal_outcome)
        if self.failure_category not in {None, expected}:
            raise ValueError("proposal failure_category disagrees with terminal_outcome")
        self.failure_category = expected
        return self


class ExecutionCharge(StrictModel):
    execution_index: int = Field(ge=0)
    action_sha256: str
    source_proposal_index: int = Field(ge=0)
    preprocess_time_sec: float | None = Field(default=0.0, ge=0.0)
    setup_time_sec: float | None = Field(default=0.0, ge=0.0)
    solve_time_sec: float | None = Field(default=0.0, ge=0.0)
    verify_time_sec: float | None = Field(default=0.0, ge=0.0)
    action_worker_wall_time_sec: float | None = Field(default=None, ge=0.0)
    action_worker_startup_time_sec: float | None = Field(default=None, ge=0.0)
    action_worker_numerical_time_sec: float | None = Field(default=None, ge=0.0)
    action_worker_exitcode: int | None = None
    action_worker_error_type: str | None = None
    action_worker_timed_out: bool = False
    peak_rss_bytes: int | None = Field(default=None, ge=0)
    baseline_rss_bytes: int | None = Field(default=None, ge=0)
    incremental_peak_rss_bytes: int | None = Field(default=None, ge=0)
    retained_rss_bytes: int | None = Field(default=None, ge=0)
    memory_estimate_bytes: int | None = Field(default=None, ge=0)
    iteration_count: int | None = Field(default=None, ge=0)
    matvec_count: int | None = Field(default=None, ge=0)
    preconditioner_apply_count: int | None = Field(default=None, ge=0)
    factor_nnz: int | None = Field(default=None, ge=0)
    fill_ratio: float | None = Field(default=None, ge=0.0)
    member_residual_histories: list[list[float]] = Field(default_factory=list)
    true_relative_residual: float | None = Field(default=None, ge=0.0)
    achieved_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    required_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage_denominator_weight: float | None = Field(default=None, ge=0.0)
    coverage_excluded_weight: float | None = Field(default=None, ge=0.0)
    accepted: bool
    failure_label: str | None = None
    failure_stage: str | None = None
    failure_category: FailureCategory | None = None
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256

    @model_validator(mode="after")
    def bind_failure_category(self) -> "ExecutionCharge":
        expected = execution_failure_category(
            accepted=self.accepted,
            failure_label=self.failure_label,
            failure_stage=self.failure_stage,
            action_worker_timed_out=self.action_worker_timed_out,
            action_worker_exitcode=self.action_worker_exitcode,
        )
        if self.failure_category not in {None, expected}:
            raise ValueError("execution failure_category disagrees with trusted evidence")
        self.failure_category = expected
        return self


class PhysicalCostLedger(StrictModel):
    analysis_time_sec: float = Field(default=0.0, ge=0.0)
    proposal_wall_time_sec: float = Field(default=0.0, ge=0.0)
    trusted_execution_wall_time_sec: float = Field(default=0.0, ge=0.0)
    trusted_execution_startup_time_sec: float = Field(default=0.0, ge=0.0)
    trusted_numerical_lifecycle_time_sec: float = Field(default=0.0, ge=0.0)
    controller_overhead_sec: float = Field(default=0.0, ge=0.0)
    time_to_first_verified_solution_sec: float | None = Field(default=None, ge=0.0)
    workload_wall_time_sec: float = Field(default=0.0, ge=0.0)
    peak_rss_bytes: int | None = Field(default=None, ge=0)
    provider_cost_usd: float = Field(default=0.0, ge=0.0)
    provider_pricing_complete: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class FormalCostSummary(StrictModel):
    """Non-overloaded cost views for search and future deployment."""

    online_selected_deployment_time_sec: float | None = Field(default=None, ge=0.0)
    online_selected_verification_time_sec: float | None = Field(default=None, ge=0.0)
    charged_search_deployment_time_sec: float | None = Field(default=None, ge=0.0)
    charged_search_verification_time_sec: float | None = Field(default=None, ge=0.0)
    charged_search_trial_lifecycle_time_sec: float | None = Field(default=None, ge=0.0)
    search_end_to_end_wall_time_sec: float = Field(default=0.0, ge=0.0)
    provider_latency_sec: float = Field(default=0.0, ge=0.0)
    controller_overhead_sec: float = Field(default=0.0, ge=0.0)
    provider_cost_usd: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    diagnostic_projected_search_plus_future_deployment_time_sec: float | None = Field(
        default=None, ge=0.0
    )
    diagnostic_amortized_time_per_future_deployment_sec: float | None = Field(
        default=None, ge=0.0
    )
    # Compatibility fields retain the historical trial-lifecycle semantics.
    selected_incumbent_numerical_cost_sec: float | None = Field(default=None, ge=0.0)
    charged_search_numerical_cost_sec: float | None = Field(default=None, ge=0.0)
    charged_search_execution_wall_sec: float = Field(default=0.0, ge=0.0)
    numerical_breakdown_complete: bool = False
    future_deployment_repetitions: int = Field(default=1, ge=1)
    projected_adaptation_plus_future_deployment_cost_sec: float | None = Field(
        default=None, ge=0.0
    )
    projected_amortized_cost_per_future_deployment_sec: float | None = Field(
        default=None, ge=0.0
    )


class FeedbackPayload(StrictModel):
    """Public fixed-parent feedback payload used by the F2 intervention."""

    arm: FeedbackArm
    parent_artifact_sha256: str
    parent_action_sha256: str
    parent_outcome_sha256: str
    payload: dict[str, Any] = Field(default_factory=dict)
    serialized_length: int = Field(ge=0)
    field_names: list[str] = Field(default_factory=list)
    placebo_source_sha256: str | None = None


class GateCheck(StrictModel):
    check_id: str
    description: str
    status: GateStatus
    evidence_artifacts: list[str] = Field(default_factory=list)
    blocking_reason: str | None = None


class FormalProtocolManifest(StrictModel):
    """Hash-bound formal campaign specification; results never mutate this object."""

    protocol_id: str
    protocol_revision: str
    code_commit: str
    workload_contracts: list[WorkloadContract]
    population: list[ProvenanceBlock]
    arms: list[ArmSpec]
    required_gate_ids: list[str]
    analysis_revision: str
    seed_registry: list[int]
    environment_artifact: str
    manifest_sha256: str | None = None


class FormalRunRecord(StrictModel):
    run_id: str
    protocol_sha256: str
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256
    workload_id: str
    contract_id: str
    arm_id: str
    proposals: list[ProposalCharge] = Field(default_factory=list)
    executions: list[ExecutionCharge] = Field(default_factory=list)
    physical_cost: PhysicalCostLedger = Field(default_factory=PhysicalCostLedger)
    terminal_outcome: TerminalOutcome
    replay_certificate_sha256: str | None = None
    public_trace_artifact: str | None = None
    private_trace_artifact: str | None = None


class FormalLifecycleIntent(StrictModel):
    initial_guess: Literal[
        "zero",
        "previous_verified_solution",
        "previous_verified_else_zero",
        "not_applicable",
    ] = "zero"
    setup_operation: Literal[
        "build", "reuse_same_matrix", "reuse_previous_matrix", "rebuild"
    ] = "build"
    krylov_recycle_dimension: int = Field(
        default=0,
        ge=0,
        le=200,
        description=(
            "Maximum number of verifier-accepted prior Arnoldi vectors to use; "
            "the trusted worker uses min(requested, available) and rejects a "
            "positive request when no valid prior vector exists"
        ),
    )
    rhs_per_setup: int = Field(default=1, ge=1)
    native_rhs_block_size: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_native_block(self) -> "FormalLifecycleIntent":
        if self.native_rhs_block_size > self.rhs_per_setup:
            raise ValueError("native_rhs_block_size cannot exceed rhs_per_setup")
        return self


class PublicMetadataEvidence(StrictModel):
    """Identity-free user metadata and computed-profile conflicts visible to policy agents."""

    claims: dict[str, bool | str] = Field(default_factory=dict)
    observed_trust_levels: list[Literal["high", "medium", "low", "unknown"]] = Field(
        default_factory=list
    )
    member_disagreements: list[str] = Field(default_factory=list)
    computed_conflicts: list[str] = Field(default_factory=list)
    profile_warnings: list[str] = Field(default_factory=list)
    authority_rule: Literal["metadata_is_advisory_computed_evidence_and_verifier_are_authoritative"] = (
        "metadata_is_advisory_computed_evidence_and_verifier_are_authoritative"
    )

    @field_validator("claims")
    @classmethod
    def validate_claims(cls, value: dict[str, bool | str]) -> dict[str, bool | str]:
        allowed = {
            "is_spd",
            "is_symmetric",
            "is_indefinite",
            "is_graph_laplacian",
            "expected_ill_conditioned",
            "multiple_rhs",
            "has_block_structure",
            "has_nullspace",
            "prefer_iterative",
            "risk_tolerance",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unsupported public metadata claims: {sorted(unknown)}")
        return value


class PublicMemoryBudgetState(StrictModel):
    remaining_proposal_slots: int = Field(ge=0)
    remaining_execution_slots: int = Field(ge=0)
    remaining_workload_deadline_sec: float | None = Field(default=None, ge=0.0)
    remaining_provider_cost_budget_usd: float | None = Field(default=None, ge=0.0)


class PublicMemoryProgressState(StrictModel):
    sequence_position: int | None = Field(default=None, ge=0)
    completed_sequence_positions: int = Field(default=0, ge=0)
    required_sequence_positions: int = Field(default=1, ge=1)
    rhs_count: int = Field(default=1, ge=1)
    latest_achieved_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    required_coverage: float = Field(ge=0.0, le=1.0)


class PublicMemoryIncumbentState(StrictModel):
    verified: bool = False
    deployment_time_sec: float | None = Field(default=None, ge=0.0)
    verification_time_sec: float | None = Field(default=None, ge=0.0)


class PublicRetrievalContext(StrictModel):
    """Independent, read-only cross-workload retrieval channel."""

    schema_version: Literal["atsolver-public-retrieval-context-v1"] = (
        "atsolver-public-retrieval-context-v1"
    )
    mode: Literal["disabled", "compatible_read_only"] = "disabled"
    cards: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_mode(self) -> "PublicRetrievalContext":
        if self.mode == "disabled" and self.cards:
            raise ValueError("disabled retrieval context cannot contain experience cards")
        return self


class PublicATSolverMemoryState(StrictModel):
    """Allowlisted working memory exposed to Recommendation/Fixing agents."""

    schema_version: Literal["atsolver-public-working-memory-v3"] = (
        "atsolver-public-working-memory-v3"
    )
    regime: Regime
    budget: PublicMemoryBudgetState
    progress: PublicMemoryProgressState
    incumbent: PublicMemoryIncumbentState
    active_policy_agent: Literal["recommendation", "fixing"]
    trusted_handoff: dict[str, Any] = Field(default_factory=dict)
    prior_committed_policy: dict[str, Any] | None = None
    current_unit_history: list[dict[str, Any]] = Field(default_factory=list)
    latest_feedback: dict[str, Any] = Field(default_factory=dict)
    branch_frontier: dict[str, Any] = Field(default_factory=dict)
    lifecycle_state: dict[str, Any] = Field(default_factory=dict)
    search_protocol_state: dict[str, Any] = Field(default_factory=dict)


class PublicWorkloadCard(StrictModel):
    """Identity-free, allowlisted card visible to the formal proposer."""

    schema_version: str = PUBLIC_CARD_SCHEMA_VERSION
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256
    regime: Regime
    n_rows: int
    n_cols: int
    nnz: int
    sparsity: float | None = None
    symmetry_error: float | None = None
    spd_confidence: Literal["high", "medium", "low", "unknown"] = "unknown"
    zero_diagonal_count: int = 0
    diagonal_dominance_score: float | None = None
    row_norm_ratio: float | None = None
    col_norm_ratio: float | None = None
    scaling_severity: float | None = None
    condition_estimate: float | None = None
    eig_min_estimate: float | None = None
    eig_max_estimate: float | None = None
    graph_component_count: int | None = Field(default=None, ge=0)
    graph_largest_component_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    graph_degree_stats: dict[str, float] = Field(default_factory=dict)
    rhs_compatibility_status: Literal["compatible", "inconsistent", "unknown"] = "unknown"
    numerical_nullity_estimate: int | None = None
    metadata_evidence: PublicMetadataEvidence = Field(default_factory=PublicMetadataEvidence)
    rhs_count: int = Field(ge=1)
    sequence_length: int = Field(ge=1)
    sequence_position: int | None = Field(default=None, ge=0)
    target_tolerance: float = Field(gt=0.0)
    coverage_threshold: float = Field(ge=0.0, le=1.0)
    coverage_weights: list[float] = Field(default_factory=lambda: [1.0], min_length=1)
    missing_result_rule: Literal["failure", "exclude_with_reason"] = "failure"
    peak_memory_bytes: int | None = Field(default=None, gt=0)
    per_action_timeout_sec: float | None = Field(default=None, gt=0.0)
    workload_deadline_sec: float | None = Field(default=None, gt=0.0)
    remaining_workload_deadline_sec: float | None = Field(default=None, ge=0.0)
    workload_deadline_scope: Literal[
        "end_to_end_orchestration", "trusted_numerical_worker"
    ] = "end_to_end_orchestration"
    provider_cost_budget_usd: float | None = Field(default=None, ge=0.0)
    remaining_provider_cost_budget_usd: float | None = Field(default=None, ge=0.0)
    remaining_proposal_slots: int = Field(ge=0)
    remaining_execution_slots: int = Field(ge=0)
    available_solvers: list[str] = Field(default_factory=list)
    available_preconditioners: list[str] = Field(default_factory=list)
    available_backends: list[str] = Field(default_factory=list)
    allow_direct: bool
    capability_record: CapabilityRecord = Field(default_factory=CapabilityRecord)
    incumbent_min_absolute_improvement_sec: float = Field(default=0.0, ge=0.0)
    incumbent_min_relative_improvement: float = Field(default=0.0, ge=0.0, lt=1.0)
    memory_contract_scope: Literal[
        "process_peak_rss",
        "incremental_numerical_rss",
        "estimated_numerical_bytes",
        "workload_retained_rss",
    ] = "process_peak_rss"
    time_contract_scope: Literal["fresh_action_worker_wall", "numerical_lifecycle"] = (
        "fresh_action_worker_wall"
    )
    deployment_repetitions: int = Field(default=1, ge=1)
    search_stopping_rule: Literal["fixed_horizon", "estimated_amortized_cost"] = (
        "fixed_horizon"
    )
    next_provider_overhead_estimate_sec: float = Field(default=0.0, ge=0.0)
    next_execution_overhead_estimate_sec: float = Field(default=0.0, ge=0.0)
    charged_search_numerical_cost_sec: float | None = Field(default=None, ge=0.0)
    verified_incumbent_numerical_cost_sec: float | None = Field(default=None, ge=0.0)
    charged_search_deployment_time_sec: float | None = Field(default=None, ge=0.0)
    charged_search_verification_time_sec: float | None = Field(default=None, ge=0.0)
    verified_incumbent_deployment_time_sec: float | None = Field(default=None, ge=0.0)
    verified_incumbent_verification_time_sec: float | None = Field(default=None, ge=0.0)
    optimization_objective: Literal[
        "feasibility_then_minimize_deployment_time",
        "feasibility_then_minimize_numerical_lifecycle_cost",
    ] = "feasibility_then_minimize_deployment_time"
    deployment_cost_terms: list[
        Literal["preprocess_time_sec", "setup_time_sec", "solve_time_sec"]
    ] = Field(
        default_factory=lambda: [
            "preprocess_time_sec",
            "setup_time_sec",
            "solve_time_sec",
        ]
    )
    verification_cost_terms: list[Literal["verify_time_sec"]] = Field(
        default_factory=lambda: ["verify_time_sec"]
    )
    numerical_lifecycle_cost_terms: list[
        Literal["preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec"]
    ] = Field(
        default_factory=lambda: [
            "preprocess_time_sec",
            "setup_time_sec",
            "solve_time_sec",
            "verify_time_sec",
        ]
    )
    separately_reported_costs: list[
        Literal["provider_latency_sec", "provider_tokens", "provider_cost_usd", "peak_rss_bytes"]
    ] = Field(
        default_factory=lambda: [
            "provider_latency_sec",
            "provider_tokens",
            "provider_cost_usd",
            "peak_rss_bytes",
        ]
    )
    active_policy_agent: Literal["recommendation", "fixing"] = "recommendation"
    agent_handoff_state: dict[str, Any] = Field(default_factory=dict)
    required_lifecycle_intervention: FormalLifecycleIntent | None = None
    action_capabilities: dict[str, Any] = Field(default_factory=dict)
    workload_summary: dict[str, Any] = Field(default_factory=dict)
    # Exact renderer statistics are supplied in every C2 channel.  Pixels are
    # transport attachments, so this numeric field remains byte-identical.
    matrix_render_statistics: dict[str, Any] = Field(default_factory=dict)
    lifecycle_state: dict[str, Any] = Field(default_factory=dict)
    search_protocol_state: dict[str, Any] = Field(default_factory=dict)
    public_history: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_context: PublicRetrievalContext = Field(default_factory=PublicRetrievalContext)
    memory_state: PublicATSolverMemoryState


class EmptyPreconditionerOptions(StrictModel):
    """No tunable preconditioner parameters are legal for this action."""


class ILUTOptions(StrictModel):
    """Strict SuperLU ILUT controls exposed by the SciPy backend."""

    drop_tol: float | None = Field(default=None, ge=1e-12, le=1.0)
    fill_factor: float | None = Field(default=None, ge=1.0, le=50.0)
    drop_rule: str | None = None
    permc_spec: Literal["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"] | None = None
    diag_pivot_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    relax: int | None = Field(default=None, ge=1, le=100)
    panel_size: int | None = Field(default=None, ge=1, le=1000)

    @field_validator("drop_rule")
    @classmethod
    def validate_drop_rule(cls, value: str | None) -> str | None:
        if value is None:
            return None
        allowed = {"basic", "prows", "column", "area", "secondary", "dynamic", "interp"}
        terms = [item.strip() for item in value.split(",") if item.strip()]
        if not terms:
            raise ValueError("drop_rule must contain at least one term")
        unknown = set(terms) - allowed
        if unknown:
            raise ValueError(f"unsupported ILUT drop_rule terms: {sorted(unknown)}")
        return ",".join(terms)


class ILUKOptions(StrictModel):
    """Natural-order level-of-fill ILU(k) controls."""

    level_of_fill: int = Field(default=0, ge=0, le=8)
    permc_spec: Literal["NATURAL"] = "NATURAL"


class AMGOptions(StrictModel):
    """Strict smoothed-aggregation AMG hierarchy and cycle controls."""

    amg_cycle: Literal["V", "W", "F", "AMLI"] | None = None
    amg_max_levels: int | None = Field(default=None, ge=1, le=100)
    amg_max_coarse: int | None = Field(default=None, ge=1, le=10000)
    amg_strength: Literal["symmetric", "classical", "evolution"] | None = None
    amg_aggregate: Literal["standard", "naive"] | None = None
    amg_smooth: Literal["jacobi", "energy"] | None = None
    amg_smoother: Literal["jacobi", "gauss_seidel", "block_gauss_seidel"] | None = None


class _FormalActionBase(StrictModel):
    solver: Literal["cg", "minres", "gmres", "fgmres", "lgmres", "bicgstab", "direct"]
    backend: Literal["scipy", "scipy_pyamg"] = "scipy"
    scaling: Literal["none", "row", "column", "row_column"] = "none"
    restart: int | None = Field(default=None, ge=1, le=200)
    maxiter: int | None = Field(default=None, ge=1, le=10000)
    tolerance_hint: float | None = Field(default=None, gt=0.0)


class FormalNoPreconditionerAction(_FormalActionBase):
    preconditioner: Literal["none"]
    preconditioner_options: EmptyPreconditionerOptions = Field(
        default_factory=EmptyPreconditionerOptions
    )


class FormalJacobiAction(_FormalActionBase):
    preconditioner: Literal["jacobi"]
    preconditioner_options: EmptyPreconditionerOptions = Field(
        default_factory=EmptyPreconditionerOptions
    )


class FormalILUTAction(_FormalActionBase):
    preconditioner: Literal["ilu"]
    preconditioner_options: ILUTOptions = Field(default_factory=ILUTOptions)


class FormalILUKAction(_FormalActionBase):
    preconditioner: Literal["ilu_k"]
    preconditioner_options: ILUKOptions = Field(default_factory=ILUKOptions)


class FormalAMGAction(_FormalActionBase):
    preconditioner: Literal["pyamg_sa"]
    preconditioner_options: AMGOptions = Field(default_factory=AMGOptions)


LegacyFormalSolverAction = Annotated[
    FormalNoPreconditionerAction
    | FormalJacobiAction
    | FormalILUTAction
    | FormalILUKAction
    | FormalAMGAction,
    Field(discriminator="preconditioner"),
]

from agentic_solver.formal_protocol.native_actions import (  # noqa: E402
    NativeSolverConfigurationAction,
)

FormalSolverAction = LegacyFormalSolverAction | NativeSolverConfigurationAction


class FormalActionProposal(StrictModel):
    """Exactly one formal action or STOP; fallback lists are structurally impossible."""

    kind: Literal["action", "stop"]
    action: FormalSolverAction | None = None
    lifecycle: FormalLifecycleIntent | None = None

    @field_validator("action", mode="before")
    @classmethod
    def normalize_action_payload(cls, value: Any) -> Any:
        # Historical builders may still construct the generic SolverActionSpec.
        # Re-parse its plain payload through the strict formal union rather than
        # accepting the generic model instance as an authority boundary bypass.
        if isinstance(value, BaseModel):
            return value.model_dump(mode="python")
        return value

    @model_validator(mode="after")
    def validate_choice(self) -> "FormalActionProposal":
        if self.kind == "action" and (self.action is None or self.lifecycle is None):
            raise ValueError("action proposals require one action and one lifecycle intent")
        if self.kind == "stop" and (self.action is not None or self.lifecycle is not None):
            raise ValueError("STOP cannot contain an action or lifecycle intent")
        return self


class FormalProposalResult(StrictModel):
    status: Literal["parsed", "malformed", "provider_failed", "not_applicable"]
    proposal: FormalActionProposal | None = None
    raw_text_sha256: str
    provider_trace: dict[str, Any] | None = None
    error_message: str | None = None
    proposal_origin: Literal[
        "live_provider", "deterministic_anchor", "deterministic_control", "scripted", "unknown"
    ] = "unknown"


class PrivateProposalRecord(StrictModel):
    """Private replay material; never included in the public projection."""

    proposal_index: int = Field(ge=0)
    proposal_sha256: str
    proposal: FormalActionProposal
    materialized_workflow: WorkflowSpec | None = None
    proposal_origin: Literal[
        "live_provider", "deterministic_anchor", "deterministic_control", "scripted", "unknown"
    ] = "unknown"
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256


class PrivateProviderAttemptRecord(StrictModel):
    """Redacted provider/parse diagnostics retained only in private artifacts."""

    proposal_index: int = Field(ge=0)
    status: Literal["parsed", "malformed", "provider_failed", "not_applicable"]
    raw_text_sha256: str
    error_message: str | None = None
    provider_trace: dict[str, Any] = Field(default_factory=dict)
    projection_schema_sha256: str = PUBLIC_CARD_PROJECTION_SCHEMA_SHA256


class FormalSingleRunResult(StrictModel):
    run: FormalRunRecord
    satisfied: bool
    accepted_action_sha256: str | None = None
    attempted_workflow_ids: list[str] = Field(default_factory=list)
    public_cards: list[PublicWorkloadCard] = Field(default_factory=list)
    agent_events: list["FormalAgentEvent"] = Field(default_factory=list)
    policy_decisions: list["FormalPolicyDecisionRecord"] = Field(default_factory=list)
    reflection_summary: "FormalReflectionSummary | None" = None
    terminal_feedback: dict[str, Any] = Field(default_factory=dict)
    cost_summary: FormalCostSummary = Field(default_factory=FormalCostSummary)


class FormalWorkload(StrictModel):
    """Private workload descriptor normalized before any public projection."""

    workload_id: str
    contract: WorkloadContract
    case_specs: list[BenchmarkCaseSpec] = Field(min_length=1)
    rhs_seeds: list[int] = Field(default_factory=lambda: [0])
    rhs_paths: list[str] = Field(default_factory=list)
    provenance_sha256s: list[str] = Field(default_factory=list)
    rhs_provenance_sha256s: list[str] = Field(default_factory=list)
    prespecified_missing_result_reasons: list[str | None] = Field(default_factory=list)
    natural_language_context: str | None = None

    @model_validator(mode="after")
    def validate_against_contract(self) -> "FormalWorkload":
        if self.provenance_sha256s and len(self.provenance_sha256s) != len(self.case_specs):
            raise ValueError("provenance_sha256s must be empty or align one-to-one with case_specs")
        if self.contract.regime == "S":
            if len(self.case_specs) != 1 or len(self.rhs_seeds) != 1:
                raise ValueError("Regime S requires one case and one RHS seed")
        elif self.contract.regime == "M":
            seeds_valid = bool(self.rhs_paths) or len(self.rhs_seeds) == self.contract.rhs_count
            if len(self.case_specs) != 1 or not seeds_valid:
                raise ValueError("Regime M requires one case and exactly contract.rhs_count seeds")
        elif self.contract.regime == "Q":
            if len(self.case_specs) != self.contract.system_count:
                raise ValueError("Regime Q case count must equal contract.system_count")
            rhs_count = self.contract.rhs_count
            system_count = self.contract.system_count
            allowed_seed_counts = (
                {1, system_count}
                if rhs_count == 1
                else {rhs_count, system_count * rhs_count}
            )
            if not self.rhs_paths and len(self.rhs_seeds) not in allowed_seed_counts:
                raise ValueError(
                    "Regime Q requires one shared/per-system seed when rhs_count=1, "
                    "or rhs_count shared seeds/system_count*rhs_count explicit seeds"
                )
        expected_members = self.contract.system_count * self.contract.rhs_count
        if self.prespecified_missing_result_reasons and len(
            self.prespecified_missing_result_reasons
        ) != expected_members:
            raise ValueError(
                "prespecified_missing_result_reasons must be empty or align with every "
                "system/RHS member"
            )
        if any(
            reason is not None and not str(reason).strip()
            for reason in self.prespecified_missing_result_reasons
        ):
            raise ValueError("missing-result reasons must be non-empty when declared")
        if self.rhs_paths and len(self.rhs_paths) != expected_members:
            raise ValueError("rhs_paths must be empty or align with every system/RHS member")
        if self.rhs_provenance_sha256s and len(self.rhs_provenance_sha256s) != expected_members:
            raise ValueError(
                "rhs_provenance_sha256s must be empty or align with every system/RHS member"
            )
        if bool(self.rhs_paths) != bool(self.rhs_provenance_sha256s):
            raise ValueError("explicit RHS paths and RHS provenance must be declared together")
        return self


class FormalAgentEvent(StrictModel):
    """Identity-free trace event for one explicit formal agent or handoff."""

    event_index: int = Field(ge=0)
    agent_id: str
    agent_role: FormalAgentRole
    event_type: FormalAgentEventType
    status: str
    proposal_index: int | None = Field(default=None, ge=0)
    execution_index: int | None = Field(default=None, ge=0)
    sequence_position: int | None = Field(default=None, ge=0)
    source_agent_id: str | None = None
    target_agent_id: str | None = None
    handoff_type: str | None = None
    evidence_sha256: str


class FormalPolicyDecisionRecord(StrictModel):
    """Human-readable, identity-free explanation of one charged policy-agent decision."""

    proposal_index: int = Field(ge=0)
    agent_role: Literal["recommendation", "fixing"]
    proposal_status: Literal["parsed", "malformed", "provider_failed", "not_applicable"]
    decision_kind: Literal["action", "stop", "unavailable"]
    action_sha256: str | None = None
    solver: str | None = None
    preconditioner: str | None = None
    lifecycle: FormalLifecycleIntent | None = None
    evidence_used: list[str] = Field(default_factory=list)
    metadata_claims_used: list[str] = Field(default_factory=list)
    diagnosis_category: str | None = None
    risk_notes: list[str] = Field(default_factory=list)
    summary: str


class FormalReflectionSummary(StrictModel):
    """Verifier-grounded comparison and reflection over all charged attempts."""

    proposal_count: int = Field(ge=0)
    trusted_execution_count: int = Field(ge=0)
    verified_success_count: int = Field(ge=0)
    first_recommendation_success: bool
    repair_triggered: bool
    repair_succeeded: bool
    verified_fix_improved_incumbent: bool
    selected_action_sha256s: list[str] = Field(default_factory=list)
    ranked_attempts: list[dict[str, Any]] = Field(default_factory=list)
    failure_label_counts: dict[str, int] = Field(default_factory=dict)
    reflection_summary: str
    memory_update_policy: Literal["disabled_during_evaluation_offline_promotion_only"] = (
        "disabled_during_evaluation_offline_promotion_only"
    )


class FormalWorkloadRunResult(StrictModel):
    """Unified public result shape for formal S, M, and Q controllers."""

    run: FormalRunRecord
    regime: Regime
    satisfied: bool
    accepted_action_sha256: str | None = None
    accepted_action_sha256s: list[str] = Field(default_factory=list)
    attempted_workflow_ids: list[str] = Field(default_factory=list)
    public_cards: list[PublicWorkloadCard] = Field(default_factory=list)
    member_feedback: list[dict[str, Any]] = Field(default_factory=list)
    lifecycle_events: list["FormalLifecycleEvent"] = Field(default_factory=list)
    private_proposals: list[PrivateProposalRecord] = Field(default_factory=list)
    private_provider_attempts: list[PrivateProviderAttemptRecord] = Field(default_factory=list)
    agent_events: list[FormalAgentEvent] = Field(default_factory=list)
    policy_decisions: list[FormalPolicyDecisionRecord] = Field(default_factory=list)
    reflection_summary: FormalReflectionSummary | None = None
    terminal_feedback: dict[str, Any] = Field(default_factory=dict)
    cost_summary: FormalCostSummary = Field(default_factory=FormalCostSummary)


class FormalLifecycleEvent(StrictModel):
    member_index: int = Field(ge=0)
    matrix_fingerprint_sha256: str
    setup_operation: Literal[
        "build", "reuse_same_matrix", "reuse_previous_matrix", "rebuild"
    ]
    krylov_recycle_dimension: int = Field(default=0, ge=0)
    setup_validity_checked: bool
    initial_guess_used: bool
    source_previous_member_verified: bool
    accepted: bool
    committed_to_sequence: bool = False


class FormalWorkerAudit(StrictModel):
    environment_fingerprint_sha256: str
    process_start_method: Literal["spawn"] = "spawn"
    worker_pid: int | None = None
    rss_start_bytes: int | None = Field(default=None, ge=0)
    rss_final_bytes: int | None = Field(default=None, ge=0)
    peak_rss_bytes: int | None = Field(default=None, ge=0)
    retained_rss_bytes: int | None = Field(default=None, ge=0)
    wall_time_sec: float = Field(ge=0.0)
    timed_out: bool = False


class IsolatedFormalWorkloadResult(StrictModel):
    result: FormalWorkloadRunResult | None = None
    worker_audit: FormalWorkerAudit
    worker_error: str | None = None


class FixedParentArtifact(StrictModel):
    """Immutable RQ2 parent action and trusted outcome shared by every child arm."""

    schema_version: Literal["atsolver.rq2-fixed-parent.v1"] = (
        "atsolver.rq2-fixed-parent.v1"
    )
    status: Literal["frozen"] = "frozen"
    campaign_id: str
    protocol_sha256: str
    workload_id: str
    contract_id: str
    parent_action_sha256: str
    parent_action: FormalActionProposal
    trusted_outcome_sha256: str
    trusted_outcome: dict[str, Any]
    parent_run_record_sha256: str
    artifact_sha256: str


class RQ2ChildEndpointRecord(StrictModel):
    """One fixed-parent child outcome with primary and secondary endpoints separated."""

    arm_id: Literal[
        "f2_none",
        "f2_scalar",
        "f2_structured",
        "f2_placebo_structured",
    ]
    child_trusted_acceptance: bool
    proposal_valid: bool
    proposal_legal: bool
    proposal_affordable: bool
    proposal_nonduplicate: bool
    branch_changed: bool | None = None
    diagnosis_relevant_change: bool | None = None
    residual_reduction: float | None = None
    residual_reduction_factor: float | None = Field(default=None, ge=0.0)
    child_numerical_cost_sec: float | None = Field(default=None, ge=0.0)


class RQ2CampaignAnalysis(StrictModel):
    """Prespecified RQ2 estimand boundary for one eligible fixed parent."""

    primary_endpoint: Literal["child_trusted_acceptance"] = (
        "child_trusted_acceptance"
    )
    primary_effect_measure: Literal["paired_risk_difference"] = (
        "paired_risk_difference"
    )
    secondary_endpoints: list[Literal[
        "proposal_validity",
        "proposal_legality",
        "proposal_affordability",
        "proposal_nonduplication",
        "branch_change",
        "diagnosis_relevant_change",
        "residual_reduction",
        "child_numerical_cost",
    ]] = Field(
        default_factory=lambda: [
            "proposal_validity",
            "proposal_legality",
            "proposal_affordability",
            "proposal_nonduplication",
            "branch_change",
            "diagnosis_relevant_change",
            "residual_reduction",
            "child_numerical_cost",
        ]
    )
    parent_artifact_sha256: str
    placebo_bank_sha256: str | None = None
    placebo_record_sha256: str
    placebo_source_provenance_sha256: str
    placebo_matching_policy: Literal[
        "post_parent_exact_failure_stage_regime_contract_stratum_fixed_schema_v3"
    ] = "post_parent_exact_failure_stage_regime_contract_stratum_fixed_schema_v3"
    children: list[RQ2ChildEndpointRecord] = Field(min_length=4, max_length=4)


class FormalArmSummary(StrictModel):
    arm_id: str
    research_question: ResearchQuestion
    workload_id: str
    declared_proposal_budget: int | None = Field(default=None, ge=1)
    declared_trusted_execution_budget: int | None = Field(default=None, ge=1)
    comparison_budget_class: str = "unspecified"
    run_count: int = Field(ge=1)
    applicable_run_count: int = Field(default=0, ge=0)
    not_applicable_run_count: int = Field(default=0, ge=0)
    satisfied_run_count: int = Field(ge=0)
    proposal_count: int = Field(ge=0)
    trusted_execution_count: int = Field(ge=0)
    provider_failure_count: int = Field(ge=0)
    total_provider_tokens: int = Field(ge=0)
    total_provider_cost_usd: float = Field(ge=0.0)
    unknown_provider_cost_count: int = Field(default=0, ge=0)
    total_time_to_first_verified_solution_sec: float | None = Field(default=None, ge=0.0)
    total_workload_wall_time_sec: float = Field(ge=0.0)
    best_verified_execution_time_sec: float | None = Field(default=None, ge=0.0)


class FormalCampaignResult(StrictModel):
    campaign_id: str
    protocol_sha256: str
    evidence_tier: Literal["development", "experience_corpus", "formal_evaluation"] = "development"
    arm_results: dict[str, list[IsolatedFormalWorkloadResult]]
    summaries: list[FormalArmSummary]
    eligibility_status: Literal["eligible", "ineligible", "not_applicable"] = "not_applicable"
    eligibility_reason: str | None = None
    integrity_violations: list[str] = Field(default_factory=list)
    private_workloads: list[FormalWorkload] = Field(default_factory=list)
    arm_execution_order: list[str] = Field(default_factory=list)
    retrieval_audit: dict[str, Any] = Field(default_factory=dict)
    fixed_parent_artifact: FixedParentArtifact | None = None
    rq2_analysis: RQ2CampaignAnalysis | None = None


class FormalProviderPlan(StrictModel):
    provider: Literal["scripted", "minimax", "gemini", "anthropic", "openai"]
    model_id: str
    transport: Literal[
        "openai_chat", "anthropic_messages", "gemini_generate_content"
    ] = "openai_chat"
    # Gemini 3.8 Flash rejects the legacy sampling knobs. ``None`` means the
    # transport omits temperature entirely; that differs from requesting zero
    # and therefore must survive in the hash-bound plan.
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    thinking_level: Literal["low", "medium", "high"] | None = None
    # The current Anthropic and OpenAI reasoning models reject temperature and
    # take a discrete effort level as their decoding setting instead. It is a
    # frozen plan field for the same reason temperature is: the preregistration
    # claims the decoding configuration was fixed before any claim-bearing run.
    effort: Literal["minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    max_completion_tokens: int = Field(default=1800, ge=1)
    timeout_sec: float = Field(default=90.0, gt=0.0)
    input_price_per_million_usd: float | None = Field(default=None, ge=0.0)
    output_price_per_million_usd: float | None = Field(default=None, ge=0.0)
    cache_read_price_per_million_usd: float | None = Field(default=None, ge=0.0)
    cache_creation_price_per_million_usd: float | None = Field(default=None, ge=0.0)
    pricing_source: str | None = None
    request_seed_supported: bool = False
    # Bound here rather than read from the environment so the retry allowance is
    # prespecified, hash-covered, and identical across every arm of a matched
    # comparison. Plans written before this field existed load with the default.
    retry_policy: ProviderRetryPolicy = Field(default_factory=ProviderRetryPolicy)

    @model_validator(mode="after")
    def validate_pricing(self) -> "FormalProviderPlan":
        prices = (self.input_price_per_million_usd, self.output_price_per_million_usd)
        if (prices[0] is None) != (prices[1] is None):
            raise ValueError("input and output prices must be both known or both omitted")
        if prices[0] is not None and not self.pricing_source:
            raise ValueError("known provider prices require pricing_source")
        cache_prices = (
            self.cache_read_price_per_million_usd,
            self.cache_creation_price_per_million_usd,
        )
        # OpenAI exposes a cached-input rate for GPT-5.6 Terra but no separate
        # cache-creation tariff.  Preserve that vendor billing model instead of
        # inventing a write price merely to satisfy the shared schema.
        if (
            self.provider != "openai"
            and (cache_prices[0] is None) != (cache_prices[1] is None)
        ):
            raise ValueError("cache read and creation prices must be both known or both omitted")
        if cache_prices[0] is not None and prices[0] is None:
            raise ValueError("cache prices require standard input and output prices")
        if self.provider == "gemini" and self.transport != "gemini_generate_content":
            raise ValueError("Gemini plans require gemini_generate_content transport")
        if self.provider != "gemini" and self.transport == "gemini_generate_content":
            raise ValueError("gemini_generate_content transport requires provider=gemini")
        if self.provider != "gemini" and self.thinking_level is not None:
            raise ValueError("thinking_level is supported only by Gemini plans")
        # MiniMax also exposes an Anthropic-compatible endpoint, so
        # `anthropic_messages` is not exclusive to provider=anthropic. Only the
        # forward direction is a contract: a first-party Anthropic plan must
        # speak the Messages API.
        if self.provider == "anthropic" and self.transport != "anthropic_messages":
            raise ValueError("Anthropic plans require anthropic_messages transport")
        if self.effort is not None and self.provider not in {"anthropic", "openai"}:
            raise ValueError("effort is supported only by Anthropic and OpenAI plans")
        if self.provider == "anthropic":
            from agentic_solver.providers.anthropic_chat import (
                EFFORT_LEVELS as ANTHROPIC_EFFORT_LEVELS,
                EFFORT_ONLY_MODELS,
            )

            if self.effort is not None and self.effort not in ANTHROPIC_EFFORT_LEVELS:
                raise ValueError(
                    f"Anthropic effort must be one of {ANTHROPIC_EFFORT_LEVELS}"
                )
            if self.model_id in EFFORT_ONLY_MODELS:
                if self.temperature is not None:
                    raise ValueError(
                        f"{self.model_id} requires sampling parameters to be omitted"
                    )
                if self.effort is None:
                    raise ValueError(f"{self.model_id} requires a frozen effort level")
        if self.provider == "openai":
            from agentic_solver.providers.openai_chat import (
                EFFORT_LEVELS as OPENAI_EFFORT_LEVELS,
                _is_effort_only,
            )

            if self.effort is not None and self.effort not in OPENAI_EFFORT_LEVELS:
                raise ValueError(
                    f"OpenAI effort must be one of {OPENAI_EFFORT_LEVELS}"
                )
            if _is_effort_only(self.model_id):
                if self.temperature is not None:
                    raise ValueError(
                        f"{self.model_id} requires sampling parameters to be omitted"
                    )
                if self.effort is None:
                    raise ValueError(f"{self.model_id} requires a frozen effort level")
        if self.provider == "gemini" and self.model_id == "gemini-3.8-flash":
            if self.temperature is not None:
                raise ValueError(
                    "gemini-3.8-flash requires deprecated sampling parameters to be omitted"
                )
            if self.thinking_level is None:
                raise ValueError("gemini-3.8-flash requires a frozen thinking_level")
        return self


class FormalWorkloadPlan(StrictModel):
    workload: FormalWorkload
    research_questions: list[ResearchQuestion] = Field(min_length=1)
    fixed_action: FormalActionProposal | None = None
    placebo_public_result: dict[str, Any] | None = None
    placebo_source_provenance_sha256: str | None = None
    q_rebuild_rule: Literal["rebuild_each_system"] | None = None

    @model_validator(mode="after")
    def validate_research_question_regime(self) -> "FormalWorkloadPlan":
        permitted = {
            "S": {"RQ1", "RQ2_F2", "RQ4"},
            "M": {"RQ3_M"},
            "Q": {"RQ3_Q"},
        }[self.workload.contract.regime]
        invalid = set(self.research_questions) - permitted
        if invalid:
            raise ValueError(f"research questions {sorted(invalid)} do not match regime {self.workload.contract.regime}")
        if any(rq in {"RQ2_F2", "RQ3_M", "RQ3_Q"} for rq in self.research_questions) and self.fixed_action is None:
            raise ValueError("F2 and RQ3 workloads require a prespecified fixed_action")
        if (self.placebo_public_result is None) != (
            self.placebo_source_provenance_sha256 is None
        ):
            raise ValueError(
                "legacy inline placebo payload and provenance must be set together"
            )
        if self.placebo_source_provenance_sha256 in set(self.workload.provenance_sha256s):
            raise ValueError("F2 placebo provenance must be disjoint from the evaluated workload")
        if "RQ3_Q" in self.research_questions and self.q_rebuild_rule is None:
            raise ValueError("RQ3-Q workloads require a prespecified q_rebuild_rule")
        if "RQ3_Q" not in self.research_questions and self.q_rebuild_rule is not None:
            raise ValueError("q_rebuild_rule is only valid for RQ3-Q workloads")
        return self


class FormalArtifactBindings(StrictModel):
    population_manifest_sha256: str
    contract_grid_sha256: str
    action_registry_sha256: str
    verifier_protocol_sha256: str
    arm_assignments_sha256: str
    lifecycle_protocol_sha256: str
    analysis_plan_sha256: str
    # Optional only for parsing superseded artifacts. Current formal preflight
    # requires both hashes before any claim-bearing execution.
    cost_upper_bound_sha256: str | None = None
    approval_record_sha256: str | None = None
    rq4_corpus_sha256: str | None = None
    f2_placebo_bank_sha256: str | None = None
    rq3_m_control_bundle_sha256: str | None = None


class FormalCampaignPlan(StrictModel):
    plan_id: str
    status: Literal["draft", "frozen"]
    purpose: Literal["development_pilot", "experience_corpus_build", "formal_evaluation"]
    protocol_sha256: str
    provider: FormalProviderPlan
    workloads: list[FormalWorkloadPlan] = Field(min_length=1)
    horizon: int = Field(default=4, ge=1)
    # Contribution C1 compares against Best-of-3; the sensitivity axes at
    # widths 4 and 12 carry their own values and are unaffected.
    best_of_n_width: int = Field(default=3, ge=1)
    seeded_repair_protocol: SeededRepairProtocol = Field(
        default_factory=lambda: SeededRepairProtocol(
            initial_width=8,
            frontier_width=2,
            repairs_per_branch=2,
        )
    )
    # Claim-bearing ATSolver plans must opt in explicitly. Baselines keep this
    # field null, so their independent or deterministic semantics are unchanged.
    sequential_atsolver_protocol: SequentialATSolverProtocol | None = None
    # Historical plans remain parseable but are rejected by execution entry
    # points. This prevents a superseded funnel artifact from silently running
    # under the sequential policy.
    single_tune_funnel_protocol: LegacySingleTuneFunnelProtocol | None = None
    rq1_arms: list[RQ1ArmId] = Field(
        default_factory=lambda: list(DEFAULT_RQ1_ARMS),
        min_length=1,
    )
    seeds: list[int] = Field(min_length=1)
    epsilon_b: float = Field(default=1e-15, gt=0.0)
    worker_timeout_sec: float = Field(default=120.0, gt=0.0)
    bootstrap_samples: int = Field(default=10000, ge=100)
    analysis_seed: int = 20260810
    failure_penalty_sec: float = Field(default=180.0, gt=0.0)
    # Optional legacy diagnostic. It is not part of the active paper study or
    # the formal campaign/aggregation pipeline.
    retiming_repeats: int | None = Field(default=None, ge=2)
    retrieval_corpus_path: str | None = None
    f2_placebo_bank_path: str | None = None
    rq3_m_control_bundle_path: str | None = None
    f2_eligibility_rule: Literal["prespecified_parent_failure"] | None = None
    retrieval_limit: int = Field(default=4, ge=1)
    analysis_revision: str
    evaluation_panel: dict[str, Any] = Field(default_factory=dict)
    arm_order_rule: Literal["sha256_campaign_seed_permutation_v1"] = "sha256_campaign_seed_permutation_v1"
    artifact_bindings: FormalArtifactBindings | None = None
    plan_sha256: str | None = None
    source_hash_verified: bool = Field(default=False, exclude=True)

    @model_validator(mode="after")
    def validate_rq1_arm_design(self) -> "FormalCampaignPlan":
        if len(set(self.rq1_arms)) != len(self.rq1_arms):
            raise ValueError("rq1_arms must be unique")
        if (
            self.sequential_atsolver_protocol is not None
            and self.single_tune_funnel_protocol is not None
        ):
            raise ValueError(
                "sequential ATSolver and legacy single-tune funnel protocols are mutually exclusive"
            )
        # Historical frozen plans remain parseable for audit/replay. Mandatory
        # anchors are enforced by the revision-aware campaign preflight instead
        # of changing the meaning of an already sealed artifact.
        return self


class FrozenExperienceEvidenceBinding(StrictModel):
    """Hashes that bind one promoted card to trusted source evidence."""

    source_campaign_sha256: str
    action_sha256: str
    execution_record_sha256: str
    verifier_record_sha256: str


class FrozenExperienceCard(StrictModel):
    schema_version: Literal["atsolver.experience-card.v2"] = "atsolver.experience-card.v2"
    card_id: str
    source_provenance_sha256: str
    source_provenance_block_sha256: str
    source_split: Literal["experience_corpus"] = "experience_corpus"
    source_arm_id: str
    public_signature: dict[str, Any]
    verified_action: FormalActionProposal
    verified_outcome: dict[str, Any]
    evidence_binding: FrozenExperienceEvidenceBinding


class FrozenExperienceCorpus(StrictModel):
    schema_version: Literal["atsolver.frozen-experience-corpus.v2"] = (
        "atsolver.frozen-experience-corpus.v2"
    )
    corpus_id: str
    source_population_sha256: str
    source_protocol_sha256: str
    promotion_policy_version: Literal[
        "selected-incumbent-positive-only-same-policy-v1"
    ] = "selected-incumbent-positive-only-same-policy-v1"
    compatibility_policy_version: Literal["public-contract-filter-v1"] = (
        "public-contract-filter-v1"
    )
    ranking_policy_version: Literal["deterministic-public-feature-rank-v1"] = (
        "deterministic-public-feature-rank-v1"
    )
    serialization_policy_version: Literal["canonical-json-utf8-byte-match-v1"] = (
        "canonical-json-utf8-byte-match-v1"
    )
    online_updates_allowed: Literal[False] = False
    cards: list[FrozenExperienceCard]
    corpus_sha256: str | None = None

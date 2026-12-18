from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from pydantic import Field, model_validator

from atsolver.numerics.hypre_native_backend import normalize_configuration
from atsolver.protocol.action_identity import public_action_branch_key
from atsolver.protocol.artifact_binding import verify_sealed_artifact
from atsolver.protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from atsolver.protocol.proposer import parse_formal_proposal
from atsolver.protocol.schemas import FormalProposalResult, PublicWorkloadCard
from atsolver.schemas import StrictModel


RQ3_M_CONTROL_SCHEMA_VERSION = "atsolver.rq3-m-control-bundle.v2"
RQ3_M_FEATURE_SCHEMA_VERSION = "atsolver.rq3-m-public-features.v1"
RQ3_M_PORTFOLIO_ACTION_IDS = (
    "gmres_none",
    "gmres_ilu",
    "fgmres_fsai",
    "gmres_amg",
    "superlu_direct",
)

SetupClass = Literal["none", "ilu", "fsai", "amg", "direct"]


class RQ3MPortfolioEntry(StrictModel):
    action_id: str
    setup_class: SetupClass
    solver: str
    preconditioner: str
    backend: Literal["hypre_native_session", "superlu_serial_session"]
    configuration: dict[str, Any]


class RQ3MActionModel(StrictModel):
    action_id: str
    development_observation_count: int = Field(ge=1)
    accepted_count: int = Field(ge=0)
    acceptance_rate: float = Field(ge=0.0, le=1.0)
    median_setup_time_sec: float = Field(ge=0.0)
    median_marginal_solve_time_sec: float = Field(ge=0.0)
    acceptance_coefficients: list[float]
    log_deployment_cost_coefficients: list[float]


class RQ3MTradeoffPair(StrictModel):
    provenance_group_sha256: str
    lower_setup_action_id: str
    higher_setup_action_id: str
    lower_setup_class: SetupClass
    higher_setup_class: SetupClass
    lower_setup_time_sec: float = Field(ge=0.0)
    higher_setup_time_sec: float = Field(ge=0.0)
    lower_setup_marginal_solve_time_sec: float = Field(ge=0.0)
    higher_setup_marginal_solve_time_sec: float = Field(ge=0.0)
    break_even_rhs_count: float = Field(gt=0.0)


class RQ3MTradeoffAudit(StrictModel):
    audit_protocol: Literal["development_only_setup_solve_crossover_v1"] = (
        "development_only_setup_solve_crossover_v1"
    )
    expert_minimum_acceptance_rate: float = Field(ge=0.0, le=1.0)
    crossover_rhs_count_min: int = Field(ge=1)
    crossover_rhs_count_max: int = Field(ge=1)
    minimum_feasible_class_groups: int = Field(ge=1)
    minimum_crossover_groups: int = Field(ge=1)
    provenance_group_count: int = Field(ge=1)
    feasible_class_group_count: int = Field(ge=0)
    crossover_group_count: int = Field(ge=0)
    crossover_pair_count: int = Field(ge=0)
    crossover_pairs: list[RQ3MTradeoffPair]
    passed: bool

    @model_validator(mode="after")
    def validate_audit(self) -> "RQ3MTradeoffAudit":
        if self.crossover_rhs_count_max < self.crossover_rhs_count_min:
            raise ValueError("RQ3-M crossover RHS range is invalid")
        expected = (
            self.feasible_class_group_count >= self.minimum_feasible_class_groups
            and self.crossover_group_count >= self.minimum_crossover_groups
        )
        if self.passed != expected:
            raise ValueError("RQ3-M tradeoff audit pass flag is inconsistent")
        return self


class FrozenRQ3MControlBundle(StrictModel):
    schema_version: Literal["atsolver.rq3-m-control-bundle.v2"] = RQ3_M_CONTROL_SCHEMA_VERSION
    status: Literal["frozen"] = "frozen"
    source_split: Literal["development"] = "development"
    feature_schema_version: Literal["atsolver.rq3-m-public-features.v1"] = RQ3_M_FEATURE_SCHEMA_VERSION
    source_plan_sha256: str
    source_evidence_sha256: str
    source_population_sha256: str
    source_provenance_sha256s: list[str] = Field(min_length=1)
    portfolio: list[RQ3MPortfolioEntry] = Field(min_length=4)
    action_models: list[RQ3MActionModel] = Field(min_length=4)
    development_tradeoff_audit: RQ3MTradeoffAudit
    surrogate_acceptance_coefficients: list[float]
    surrogate_log_cost_coefficients: list[float]
    ridge_penalty: float = Field(gt=0.0)
    expert_minimum_acceptance_rate: float = Field(ge=0.0, le=1.0)
    surrogate_prior_precision: float = Field(gt=0.0)
    surrogate_exploration_scale: float = Field(ge=0.0)
    model_search_policy: Literal["frozen_ranker_then_scalar_feedback_without_extra_trials_v1"] = (
        "frozen_ranker_then_scalar_feedback_without_extra_trials_v1"
    )
    artifact_sha256: str

    @model_validator(mode="after")
    def validate_bundle(self) -> "FrozenRQ3MControlBundle":
        portfolio_ids = [entry.action_id for entry in self.portfolio]
        model_ids = [model.action_id for model in self.action_models]
        if len(set(portfolio_ids)) != len(portfolio_ids):
            raise ValueError("RQ3-M portfolio action IDs must be unique")
        if sorted(portfolio_ids) != sorted(model_ids):
            raise ValueError("RQ3-M action models must cover the frozen portfolio exactly")
        if not self.development_tradeoff_audit.passed:
            raise ValueError("RQ3-M development evidence lacks the prespecified tradeoff")
        expected_width = len(rq3_m_surrogate_features_from_values([0.0] * 9, self.portfolio[0]))
        if len(self.surrogate_acceptance_coefficients) != expected_width:
            raise ValueError("RQ3-M acceptance surrogate width is invalid")
        if len(self.surrogate_log_cost_coefficients) != expected_width:
            raise ValueError("RQ3-M cost surrogate width is invalid")
        payload = self.model_dump(mode="json")
        if not verify_sealed_artifact(payload):
            raise ValueError("RQ3-M control bundle seal is invalid")
        return self


def native_rq3_m_portfolio() -> list[RQ3MPortfolioEntry]:

    iterative = [
        ("gmres_none", "none", "gmres", "none"),
        ("gmres_ilu", "ilu", "gmres", "ilu"),
        ("fgmres_fsai", "fsai", "fgmres", "fsai"),
        ("gmres_amg", "amg", "gmres", "amg"),
    ]
    if tuple(row[0] for row in iterative) + ("superlu_direct",) != (RQ3_M_PORTFOLIO_ACTION_IDS):
        raise AssertionError("RQ3-M portfolio IDs drifted")
    entries = []
    for action_id, setup_class, solver, preconditioner in iterative:
        configuration = normalize_configuration(
            {
                "solver": {
                    "method": solver,
                    "max_iter": 1000,
                    **({"krylov_dim": 30} if solver in {"gmres", "fgmres"} else {}),
                },
                "preconditioner": {
                    "family": preconditioner,
                    **({preconditioner: {}} if preconditioner in {"ilu", "fsai", "amg"} else {}),
                },
            },
            trusted_spd=preconditioner == "fsai",
        )
        entries.append(
            RQ3MPortfolioEntry(
                action_id=action_id,
                setup_class=setup_class,
                solver=solver,
                preconditioner=preconditioner,
                backend="hypre_native_session",
                configuration=configuration,
            )
        )
    entries.append(
        RQ3MPortfolioEntry(
            action_id="superlu_direct",
            setup_class="direct",
            solver="direct",
            preconditioner="none",
            backend="superlu_serial_session",
            configuration={
                "column_ordering": "colamd",
                "equilibration": True,
                "symmetric_mode": False,
                "diagonal_pivot_threshold": 1.0,
            },
        )
    )
    return entries


def rq3_m_public_features(card: PublicWorkloadCard) -> list[float]:

    return [
        1.0,
        math.log1p(card.n_rows),
        math.log1p(card.nnz),
        math.log1p(card.rhs_count),
        -math.log10(card.target_tolerance),
        _finite_or_zero(card.symmetry_error),
        float(card.spd_confidence == "high"),
        math.log1p(card.peak_memory_bytes or 0),
        math.log1p(card.per_action_timeout_sec or 0.0),
    ]


def instantiate_rq3_m_action(
    entry: RQ3MPortfolioEntry,
    card: PublicWorkloadCard,
    *,
    rebuild_every_rhs: bool = False,
) -> FormalProposalResult:
    legal_pairs = {
        (str(pair[0]), str(pair[1]))
        for pair in card.action_capabilities.get("solver_preconditioner_pairs", [])
        if isinstance(pair, list) and len(pair) == 2
    }
    if (entry.solver, entry.preconditioner) not in legal_pairs:
        return _not_applicable(f"rq3_m_action_not_legal:{entry.action_id}")
    if entry.backend not in card.available_backends:
        return _not_applicable(f"rq3_m_backend_not_available:{entry.action_id}")
    rhs_per_setup = 1 if rebuild_every_rhs else card.rhs_count
    native_rhs_block_size = card.rhs_count if entry.backend == "superlu_serial_session" else 1
    payload = {
        "kind": "action",
        "action": {
            "execution_platform": NATIVE_EXECUTION_PLATFORM,
            "backend": entry.backend,
            "configuration": entry.configuration,
        },
        "lifecycle": {
            "initial_guess": "not_applicable" if entry.solver == "direct" else "zero",
            "setup_operation": "build",
            "rhs_per_setup": rhs_per_setup,
            "native_rhs_block_size": min(native_rhs_block_size, rhs_per_setup),
        },
    }
    return parse_formal_proposal(json.dumps(payload, sort_keys=True), proposal_origin="deterministic_control")


@dataclass
class FrozenRQ3MExpertProposer:
    bundle: FrozenRQ3MControlBundle

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        attempted = _attempted_action_ids(card, self.bundle.portfolio)
        ranked = [
            entry
            for entry in _expert_ranked_legal_entries(self.bundle, card)
            if entry.action_id not in attempted
        ]
        if not ranked:
            return _stop_proposal()
        return instantiate_rq3_m_action(ranked[0], card)


def _expert_ranked_legal_entries(
    bundle: FrozenRQ3MControlBundle,
    card: PublicWorkloadCard,
) -> list[RQ3MPortfolioEntry]:
    legal = _legal_entries(bundle.portfolio, card)
    if not legal:
        return []
    models = {model.action_id: model for model in bundle.action_models}

    def score(entry: RQ3MPortfolioEntry) -> tuple[int, float, float, str]:
        model = models[entry.action_id]
        return (
            int(model.acceptance_rate < bundle.expert_minimum_acceptance_rate),
            model.median_setup_time_sec + card.rhs_count * model.median_marginal_solve_time_sec,
            -model.acceptance_rate,
            entry.action_id,
        )

    return sorted(legal, key=score)


@dataclass
class FrozenRQ3MRankerProposer:
    bundle: FrozenRQ3MControlBundle

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        attempted = _attempted_action_ids(card, self.bundle.portfolio)
        ranked = [
            entry for entry in _ranked_legal_entries(self.bundle, card) if entry.action_id not in attempted
        ]
        if not ranked:
            return _stop_proposal()
        return instantiate_rq3_m_action(ranked[0], card)


@dataclass
class FrozenRQ3MModelSearchProposer:
    bundle: FrozenRQ3MControlBundle

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        attempted_action_ids = _attempted_action_ids(card, self.bundle.portfolio)
        ranked = [
            entry
            for entry in _posterior_ranked_legal_entries(self.bundle, card)
            if entry.action_id not in attempted_action_ids
        ]
        if not ranked:
            return _stop_proposal()
        selected = ranked[0]
        return instantiate_rq3_m_action(selected, card)


def _stop_proposal() -> FormalProposalResult:
    return parse_formal_proposal(
        '{"kind":"stop","action":null,"lifecycle":null}',
        proposal_origin="deterministic_control",
    )


def _ranked_legal_entries(
    bundle: FrozenRQ3MControlBundle, card: PublicWorkloadCard
) -> list[RQ3MPortfolioEntry]:
    features = np.asarray(rq3_m_public_features(card), dtype=float)
    models = {model.action_id: model for model in bundle.action_models}

    def score(entry: RQ3MPortfolioEntry) -> tuple[float, float, str]:
        model = models[entry.action_id]
        acceptance = float(np.dot(features, model.acceptance_coefficients))
        log_cost = float(np.dot(features, model.log_deployment_cost_coefficients))
        return (-acceptance, log_cost, entry.action_id)

    return sorted(_legal_entries(bundle.portfolio, card), key=score)


def _posterior_ranked_legal_entries(
    bundle: FrozenRQ3MControlBundle,
    card: PublicWorkloadCard,
) -> list[RQ3MPortfolioEntry]:

    prior_precision = float(bundle.surrogate_prior_precision)
    prior_acceptance = np.asarray(bundle.surrogate_acceptance_coefficients, dtype=float)
    prior_cost = np.asarray(bundle.surrogate_log_cost_coefficients, dtype=float)
    width = prior_acceptance.shape[0]
    precision = np.eye(width, dtype=float) * prior_precision
    acceptance_rhs = prior_precision * prior_acceptance
    cost_rhs = prior_precision * prior_cost

    by_branch = {(entry.solver, entry.preconditioner): entry for entry in bundle.portfolio}
    for row in card.public_history:
        branch = public_action_branch_key(dict(row.get("action") or {}))
        entry = by_branch.get(branch)
        scalar = row.get("scalar_feedback")
        if entry is None or not isinstance(scalar, dict):
            continue
        features = np.asarray(
            rq3_m_surrogate_features_from_values(rq3_m_public_features(card), entry),
            dtype=float,
        )
        precision += np.outer(features, features)
        acceptance_rhs += features * float(bool(scalar.get("accepted", False)))
        runtime = _finite_nonnegative_or_none(scalar.get("runtime_sec"))
        if runtime is not None:
            cost_rhs += features * math.log1p(runtime)

    acceptance_coefficients = np.linalg.solve(precision, acceptance_rhs)
    cost_coefficients = np.linalg.solve(precision, cost_rhs)
    covariance = np.linalg.inv(precision)

    def score(entry: RQ3MPortfolioEntry) -> tuple[float, float, str]:
        features = np.asarray(
            rq3_m_surrogate_features_from_values(rq3_m_public_features(card), entry),
            dtype=float,
        )
        mean_acceptance = float(features @ acceptance_coefficients)
        uncertainty = math.sqrt(max(0.0, float(features @ covariance @ features)))
        acquisition = mean_acceptance + float(bundle.surrogate_exploration_scale) * uncertainty
        predicted_log_cost = float(features @ cost_coefficients)
        return (-acquisition, predicted_log_cost, entry.action_id)

    return sorted(_legal_entries(bundle.portfolio, card), key=score)


def rq3_m_surrogate_features_from_values(
    workload_features: Sequence[float],
    entry: RQ3MPortfolioEntry,
) -> list[float]:

    if len(workload_features) != 9:
        raise ValueError("RQ3-M surrogate requires the frozen nine-field workload schema")
    setup_classes: tuple[SetupClass, ...] = ("none", "ilu", "fsai", "amg", "direct")
    one_hot = [float(entry.setup_class == setup_class) for setup_class in setup_classes]
    log_rhs = float(workload_features[3])
    return [*map(float, workload_features), *one_hot, *[log_rhs * value for value in one_hot]]


def _legal_entries(
    entries: Sequence[RQ3MPortfolioEntry], card: PublicWorkloadCard
) -> list[RQ3MPortfolioEntry]:
    legal_pairs = {
        (str(pair[0]), str(pair[1]))
        for pair in card.action_capabilities.get("solver_preconditioner_pairs", [])
        if isinstance(pair, list) and len(pair) == 2
    }
    return [
        entry
        for entry in entries
        if (entry.solver, entry.preconditioner) in legal_pairs and entry.backend in card.available_backends
    ]


def _attempted_action_ids(card: PublicWorkloadCard, entries: Sequence[RQ3MPortfolioEntry]) -> set[str]:
    by_branch = {(entry.solver, entry.preconditioner): entry.action_id for entry in entries}
    attempted = set()
    for row in card.public_history:
        branch = public_action_branch_key(dict(row.get("action") or {}))
        if branch in by_branch:
            attempted.add(by_branch[branch])
    return attempted


def _finite_or_zero(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else 0.0


def _finite_nonnegative_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0.0 else None


def _not_applicable(reason: str) -> FormalProposalResult:
    return FormalProposalResult(
        status="not_applicable",
        proposal=None,
        raw_text_sha256=hashlib.sha256(reason.encode("utf-8")).hexdigest(),
        error_message=reason,
        proposal_origin="deterministic_control",
    )

"""Frozen native controls for the primary multi-RHS amortization study.

The numerical portfolio is prespecified in code.  Development evidence is used
only to fit transparent cost statistics and deterministic ranking models; formal
evaluation cards never update the frozen bundle.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from pydantic import Field, model_validator

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.formal_protocol.action_identity import public_action_branch_key
from agentic_solver.formal_protocol.artifact_binding import seal_artifact, verify_sealed_artifact
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.schemas import FormalProposalResult, PublicWorkloadCard
from agentic_solver.schemas import StrictModel


RQ3_M_CONTROL_SCHEMA_VERSION = "atsolver.rq3-m-control-bundle.v2"
RQ3_M_FEATURE_SCHEMA_VERSION = "atsolver.rq3-m-public-features.v1"
RQ3_M_PORTFOLIO_PROBE_PREFIX = "rq3m_portfolio_probe__"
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


class RQ3MDevelopmentObservation(StrictModel):
    source_campaign_sha256: str
    source_workload_sha256: str
    source_provenance_sha256s: list[str] = Field(min_length=1)
    action_id: str
    public_features: list[float]
    accepted: bool
    achieved_coverage: float = Field(ge=0.0, le=1.0)
    setup_time_sec: float = Field(ge=0.0)
    solve_time_sec: float = Field(ge=0.0)
    verify_time_sec: float = Field(ge=0.0)
    peak_rss_bytes: int | None = Field(default=None, ge=0)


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
    audit_protocol: Literal[
        "development_only_setup_solve_crossover_v1"
    ] = "development_only_setup_solve_crossover_v1"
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
    schema_version: Literal["atsolver.rq3-m-control-bundle.v2"] = (
        RQ3_M_CONTROL_SCHEMA_VERSION
    )
    status: Literal["frozen"] = "frozen"
    source_split: Literal["development"] = "development"
    feature_schema_version: Literal["atsolver.rq3-m-public-features.v1"] = (
        RQ3_M_FEATURE_SCHEMA_VERSION
    )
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
    model_search_policy: Literal[
        "frozen_ranker_then_scalar_feedback_without_extra_trials_v1"
    ] = "frozen_ranker_then_scalar_feedback_without_extra_trials_v1"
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
    """Return the prespecified low-to-high setup-cost native portfolio."""

    iterative = [
        ("gmres_none", "none", "gmres", "none"),
        ("gmres_ilu", "ilu", "gmres", "ilu"),
        ("fgmres_fsai", "fsai", "fgmres", "fsai"),
        ("gmres_amg", "amg", "gmres", "amg"),
    ]
    if tuple(row[0] for row in iterative) + ("superlu_direct",) != (
        RQ3_M_PORTFOLIO_ACTION_IDS
    ):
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
                    **(
                        {preconditioner: {}}
                        if preconditioner in {"ilu", "fsai", "amg"}
                        else {}
                    ),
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
    """Project only identity-free card fields into the frozen ranker."""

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
    return parse_formal_proposal(
        json.dumps(payload, sort_keys=True), proposal_origin="deterministic_control"
    )


@dataclass
class NativeRQ3MPortfolioProposer:
    action_id: str
    rebuild_every_rhs: bool = False

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        entry = _entry_by_id(native_rq3_m_portfolio(), self.action_id)
        return instantiate_rq3_m_action(
            entry, card, rebuild_every_rhs=self.rebuild_every_rhs
        )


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
            model.median_setup_time_sec
            + card.rhs_count * model.median_marginal_solve_time_sec,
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
            entry
            for entry in _ranked_legal_entries(self.bundle, card)
            if entry.action_id not in attempted
        ]
        if not ranked:
            return _stop_proposal()
        return instantiate_rq3_m_action(ranked[0], card)


@dataclass
class FrozenRQ3MModelSearchProposer:
    """Budgeted surrogate search with current-workload scalar observations."""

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


def build_frozen_rq3_m_control_bundle(
    observations: Sequence[RQ3MDevelopmentObservation],
    *,
    source_plan_sha256: str,
    source_evidence_sha256: str,
    source_population_sha256: str,
    ridge_penalty: float = 1.0,
    expert_minimum_acceptance_rate: float = 0.5,
    surrogate_prior_precision: float = 1.0,
    surrogate_exploration_scale: float = 0.25,
    crossover_rhs_count_min: int = 2,
    crossover_rhs_count_max: int = 32,
    minimum_feasible_class_groups: int = 1,
    minimum_crossover_groups: int = 1,
) -> FrozenRQ3MControlBundle:
    portfolio = native_rq3_m_portfolio()
    by_action: dict[str, list[RQ3MDevelopmentObservation]] = {
        entry.action_id: [] for entry in portfolio
    }
    for observation in observations:
        if observation.action_id not in by_action:
            raise ValueError(f"unknown RQ3-M development action: {observation.action_id}")
        by_action[observation.action_id].append(observation)
    if any(not rows for rows in by_action.values()):
        missing = sorted(action_id for action_id, rows in by_action.items() if not rows)
        raise ValueError(f"development evidence does not cover the portfolio: {missing}")
    feature_widths = {len(row.public_features) for row in observations}
    if feature_widths != {9}:
        raise ValueError("RQ3-M development observations use an unexpected feature schema")
    models = []
    for entry in portfolio:
        rows = by_action[entry.action_id]
        x = np.asarray([row.public_features for row in rows], dtype=float)
        accepted = np.asarray([float(row.accepted) for row in rows], dtype=float)
        deployment = np.asarray(
            [row.setup_time_sec + row.solve_time_sec for row in rows], dtype=float
        )
        penalty = max(float(np.max(deployment)), 1.0) * 2.0
        cost_targets = np.log1p(
            np.asarray(
                [cost if row.accepted else penalty for row, cost in zip(rows, deployment, strict=True)],
                dtype=float,
            )
        )
        accepted_rows = [row for row in rows if row.accepted]
        cost_rows = accepted_rows or rows
        models.append(
            RQ3MActionModel(
                action_id=entry.action_id,
                development_observation_count=len(rows),
                accepted_count=len(accepted_rows),
                acceptance_rate=float(np.mean(accepted)),
                median_setup_time_sec=float(
                    np.median([row.setup_time_sec for row in cost_rows])
                ),
                median_marginal_solve_time_sec=float(
                    np.median([row.solve_time_sec / max(1, _rhs_from_features(row.public_features)) for row in cost_rows])
                ),
                acceptance_coefficients=_ridge(x, accepted, ridge_penalty).tolist(),
                log_deployment_cost_coefficients=_ridge(
                    x, cost_targets, ridge_penalty
                ).tolist(),
            )
        )
    global_x = np.asarray(
        [
            rq3_m_surrogate_features_from_values(
                row.public_features,
                _entry_by_id(portfolio, row.action_id),
            )
            for row in observations
        ],
        dtype=float,
    )
    global_accepted = np.asarray(
        [float(row.accepted) for row in observations], dtype=float
    )
    global_deployment = np.asarray(
        [row.setup_time_sec + row.solve_time_sec for row in observations], dtype=float
    )
    global_failure_penalty = max(float(np.max(global_deployment)), 1.0) * 2.0
    global_cost_targets = np.log1p(
        np.asarray(
            [
                cost if row.accepted else global_failure_penalty
                for row, cost in zip(observations, global_deployment, strict=True)
            ],
            dtype=float,
        )
    )
    tradeoff_audit = _build_tradeoff_audit(
        observations,
        portfolio,
        expert_minimum_acceptance_rate=expert_minimum_acceptance_rate,
        crossover_rhs_count_min=crossover_rhs_count_min,
        crossover_rhs_count_max=crossover_rhs_count_max,
        minimum_feasible_class_groups=minimum_feasible_class_groups,
        minimum_crossover_groups=minimum_crossover_groups,
    )
    if not tradeoff_audit.passed:
        raise ValueError(
            "RQ3-M development evidence does not satisfy the prespecified "
            "setup-versus-solve tradeoff audit"
        )
    payload = {
        "schema_version": RQ3_M_CONTROL_SCHEMA_VERSION,
        "status": "frozen",
        "source_split": "development",
        "feature_schema_version": RQ3_M_FEATURE_SCHEMA_VERSION,
        "source_plan_sha256": source_plan_sha256,
        "source_evidence_sha256": source_evidence_sha256,
        "source_population_sha256": source_population_sha256,
        "source_provenance_sha256s": sorted(
            {value for row in observations for value in row.source_provenance_sha256s}
        ),
        "portfolio": [entry.model_dump(mode="json") for entry in portfolio],
        "action_models": [model.model_dump(mode="json") for model in models],
        "development_tradeoff_audit": tradeoff_audit.model_dump(mode="json"),
        "surrogate_acceptance_coefficients": _ridge(
            global_x, global_accepted, ridge_penalty
        ).tolist(),
        "surrogate_log_cost_coefficients": _ridge(
            global_x, global_cost_targets, ridge_penalty
        ).tolist(),
        "ridge_penalty": ridge_penalty,
        "expert_minimum_acceptance_rate": expert_minimum_acceptance_rate,
        "surrogate_prior_precision": surrogate_prior_precision,
        "surrogate_exploration_scale": surrogate_exploration_scale,
        "model_search_policy": "frozen_ranker_then_scalar_feedback_without_extra_trials_v1",
    }
    return FrozenRQ3MControlBundle.model_validate(seal_artifact(payload))


def _build_tradeoff_audit(
    observations: Sequence[RQ3MDevelopmentObservation],
    portfolio: Sequence[RQ3MPortfolioEntry],
    *,
    expert_minimum_acceptance_rate: float,
    crossover_rhs_count_min: int,
    crossover_rhs_count_max: int,
    minimum_feasible_class_groups: int,
    minimum_crossover_groups: int,
) -> RQ3MTradeoffAudit:
    by_group_action: dict[
        tuple[str, str], list[RQ3MDevelopmentObservation]
    ] = {}
    for row in observations:
        provenance_group_sha256 = canonical_sha256(
            sorted(row.source_provenance_sha256s)
        )
        by_group_action.setdefault(
            (provenance_group_sha256, row.action_id), []
        ).append(row)

    entries = {entry.action_id: entry for entry in portfolio}
    provenance_groups = sorted({key[0] for key in by_group_action})
    feasible_class_group_count = 0
    crossover_groups = set()
    pairs: list[RQ3MTradeoffPair] = []
    for provenance_group_sha256 in provenance_groups:
        summaries: list[tuple[RQ3MPortfolioEntry, float, float]] = []
        for action_id, entry in entries.items():
            rows = by_group_action.get((provenance_group_sha256, action_id), [])
            if not rows:
                continue
            acceptance_rate = sum(row.accepted for row in rows) / len(rows)
            accepted = [row for row in rows if row.accepted]
            if acceptance_rate < expert_minimum_acceptance_rate or not accepted:
                continue
            setup = float(np.median([row.setup_time_sec for row in accepted]))
            marginal = float(
                np.median(
                    [
                        row.solve_time_sec
                        / max(1, _rhs_from_features(row.public_features))
                        for row in accepted
                    ]
                )
            )
            summaries.append((entry, setup, marginal))
        if len({entry.setup_class for entry, _, _ in summaries}) >= 2:
            feasible_class_group_count += 1
        for lower_entry, lower_setup, lower_marginal in summaries:
            for higher_entry, higher_setup, higher_marginal in summaries:
                if lower_entry.action_id >= higher_entry.action_id:
                    continue
                low_entry = lower_entry
                high_entry = higher_entry
                low_setup = lower_setup
                high_setup = higher_setup
                low_marginal = lower_marginal
                high_marginal = higher_marginal
                if low_setup > high_setup:
                    low_entry, high_entry = high_entry, low_entry
                    low_setup, high_setup = high_setup, low_setup
                    low_marginal, high_marginal = high_marginal, low_marginal
                if not (low_setup < high_setup and low_marginal > high_marginal):
                    continue
                break_even = (high_setup - low_setup) / (low_marginal - high_marginal)
                if not (
                    crossover_rhs_count_min
                    <= break_even
                    <= crossover_rhs_count_max
                ):
                    continue
                crossover_groups.add(provenance_group_sha256)
                pairs.append(
                    RQ3MTradeoffPair(
                        provenance_group_sha256=provenance_group_sha256,
                        lower_setup_action_id=low_entry.action_id,
                        higher_setup_action_id=high_entry.action_id,
                        lower_setup_class=low_entry.setup_class,
                        higher_setup_class=high_entry.setup_class,
                        lower_setup_time_sec=low_setup,
                        higher_setup_time_sec=high_setup,
                        lower_setup_marginal_solve_time_sec=low_marginal,
                        higher_setup_marginal_solve_time_sec=high_marginal,
                        break_even_rhs_count=break_even,
                    )
                )
    passed = (
        feasible_class_group_count >= minimum_feasible_class_groups
        and len(crossover_groups) >= minimum_crossover_groups
    )
    return RQ3MTradeoffAudit(
        expert_minimum_acceptance_rate=expert_minimum_acceptance_rate,
        crossover_rhs_count_min=crossover_rhs_count_min,
        crossover_rhs_count_max=crossover_rhs_count_max,
        minimum_feasible_class_groups=minimum_feasible_class_groups,
        minimum_crossover_groups=minimum_crossover_groups,
        provenance_group_count=len(provenance_groups),
        feasible_class_group_count=feasible_class_group_count,
        crossover_group_count=len(crossover_groups),
        crossover_pair_count=len(pairs),
        crossover_pairs=sorted(
            pairs,
            key=lambda row: (
                row.provenance_group_sha256,
                row.break_even_rhs_count,
                row.lower_setup_action_id,
                row.higher_setup_action_id,
            ),
        ),
        passed=passed,
    )


def load_frozen_rq3_m_control_bundle(path: Path) -> FrozenRQ3MControlBundle:
    return FrozenRQ3MControlBundle.model_validate_json(path.read_text(encoding="utf-8"))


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
    """Rank legal actions with a frozen prior updated by this workload only."""

    prior_precision = float(bundle.surrogate_prior_precision)
    prior_acceptance = np.asarray(
        bundle.surrogate_acceptance_coefficients, dtype=float
    )
    prior_cost = np.asarray(bundle.surrogate_log_cost_coefficients, dtype=float)
    width = prior_acceptance.shape[0]
    precision = np.eye(width, dtype=float) * prior_precision
    acceptance_rhs = prior_precision * prior_acceptance
    cost_rhs = prior_precision * prior_cost

    by_branch = {
        (entry.solver, entry.preconditioner): entry for entry in bundle.portfolio
    }
    for row in card.public_history:
        branch = public_action_branch_key(dict(row.get("action") or {}))
        entry = by_branch.get(branch)
        scalar = row.get("scalar_feedback")
        if entry is None or not isinstance(scalar, dict):
            continue
        features = np.asarray(
            rq3_m_surrogate_features_from_values(
                rq3_m_public_features(card), entry
            ),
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
            rq3_m_surrogate_features_from_values(
                rq3_m_public_features(card), entry
            ),
            dtype=float,
        )
        mean_acceptance = float(features @ acceptance_coefficients)
        uncertainty = math.sqrt(max(0.0, float(features @ covariance @ features)))
        acquisition = (
            mean_acceptance
            + float(bundle.surrogate_exploration_scale) * uncertainty
        )
        predicted_log_cost = float(features @ cost_coefficients)
        return (-acquisition, predicted_log_cost, entry.action_id)

    return sorted(_legal_entries(bundle.portfolio, card), key=score)


def rq3_m_surrogate_features_from_values(
    workload_features: Sequence[float],
    entry: RQ3MPortfolioEntry,
) -> list[float]:
    """Combine public workload features with a prespecified setup-class encoding."""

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
        if (entry.solver, entry.preconditioner) in legal_pairs
        and entry.backend in card.available_backends
    ]


def _attempted_action_ids(
    card: PublicWorkloadCard, entries: Sequence[RQ3MPortfolioEntry]
) -> set[str]:
    by_branch = {(entry.solver, entry.preconditioner): entry.action_id for entry in entries}
    attempted = set()
    for row in card.public_history:
        branch = public_action_branch_key(dict(row.get("action") or {}))
        if branch in by_branch:
            attempted.add(by_branch[branch])
    return attempted


def _entry_by_id(
    entries: Sequence[RQ3MPortfolioEntry], action_id: str
) -> RQ3MPortfolioEntry:
    for entry in entries:
        if entry.action_id == action_id:
            return entry
    raise ValueError(f"unknown RQ3-M portfolio action: {action_id}")


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    regularizer = np.eye(x.shape[1], dtype=float) * float(penalty)
    regularizer[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + regularizer, x.T @ y)


def _rhs_from_features(features: Sequence[float]) -> int:
    return max(1, int(round(math.expm1(float(features[3])))))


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


__all__ = [
    "FrozenRQ3MControlBundle",
    "FrozenRQ3MExpertProposer",
    "FrozenRQ3MModelSearchProposer",
    "FrozenRQ3MRankerProposer",
    "NativeRQ3MPortfolioProposer",
    "RQ3MDevelopmentObservation",
    "RQ3MPortfolioEntry",
    "RQ3MTradeoffAudit",
    "RQ3MTradeoffPair",
    "RQ3_M_CONTROL_SCHEMA_VERSION",
    "RQ3_M_PORTFOLIO_PROBE_PREFIX",
    "build_frozen_rq3_m_control_bundle",
    "instantiate_rq3_m_action",
    "load_frozen_rq3_m_control_bundle",
    "native_rq3_m_portfolio",
    "rq3_m_public_features",
]

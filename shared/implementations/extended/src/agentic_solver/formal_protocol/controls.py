"""Explicit non-LLM controls for formal matched comparisons."""

from __future__ import annotations

import json
import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Any

from agentic_solver.formal_protocol.proposer import FormalProposer, parse_formal_proposal
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.formal_protocol.schemas import FormalProposalResult, PublicWorkloadCard
from agentic_linear_solver.hypre_native_backend import normalize_configuration


def _response(
    card: PublicWorkloadCard,
    *,
    solver: str,
    preconditioner: str,
    proposal_origin: str = "deterministic_control",
    restart: int | None = None,
    maxiter: int | None = 1000,
    scaling: str = "none",
    preconditioner_options: dict[str, Any] | None = None,
) -> FormalProposalResult:
    # Standalone controls must initialize their own trusted numerical state.
    # M builds once for the batch; Q sees a new matrix at each sequence step.
    setup_operation = "rebuild" if card.regime == "Q" else "build"
    payload = {
        "kind": "action",
        "action": {
            "solver": solver,
            "preconditioner": preconditioner,
            "backend": "scipy_pyamg" if preconditioner == "pyamg_sa" else "scipy",
            "scaling": scaling,
            "restart": restart,
            "maxiter": maxiter,
            "tolerance_hint": None,
            "preconditioner_options": dict(preconditioner_options or {}),
        },
        "lifecycle": {"initial_guess": "zero", "setup_operation": setup_operation},
    }
    return parse_formal_proposal(
        json.dumps(payload, sort_keys=True),
        proposal_origin=proposal_origin,
    )


@dataclass
class FixedGmresNoPreconditionerProposer:
    """Auditable fixed GMRES/no-preconditioner reference.

    This is intentionally not called a package default: restart=40 and
    maxiter=1000 are frozen experiment settings rather than SciPy defaults.
    """

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        return _response(
            card,
            solver="gmres",
            preconditioner="none",
            restart=40,
            maxiter=1000,
        )


@dataclass
class SciPySparseDirectDefaultProposer:
    """Explicit SciPy sparse-direct package anchor.

    SciPy does not expose an automatic sparse solver selector. The least
    ambiguous package-level anchor is therefore ``scipy.sparse.linalg.spsolve``:
    direct solve, no preconditioner, and no iterative tuning fields. If a
    workload contract forbids direct methods, the control is recorded as not
    applicable rather than silently substituting GMRES or charging a failure.
    """

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        advertised_pairs = {
            tuple(pair)
            for pair in card.action_capabilities.get("solver_preconditioner_pairs", [])
        }
        if not card.allow_direct or ("direct", "none") not in advertised_pairs:
            reason = "package_default_sparse_direct_not_in_effective_legal_space"
            return FormalProposalResult(
                status="not_applicable",
                proposal=None,
                raw_text_sha256=hashlib.sha256(reason.encode("ascii")).hexdigest(),
                error_message=reason,
                proposal_origin="deterministic_control",
            )
        return _response(
            card,
            solver="direct",
            preconditioner="none",
            restart=None,
            maxiter=None,
        )


@dataclass
class PackageDefaultProposer:
    """Execution-platform-specific fixed library-default baseline.

    Legacy plans retain the historical SciPy sparse-direct anchor.  Native
    plans use HYPRE's canonical GMRES+AMG starting configuration.  Neither
    branch calls an LLM, inspects feedback, or substitutes another action.
    """

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        if (
            card.action_capabilities.get("execution_platform")
            != NATIVE_EXECUTION_PLATFORM
        ):
            return SciPySparseDirectDefaultProposer().propose(card)
        advertised_pairs = {
            tuple(pair)
            for pair in card.action_capabilities.get(
                "solver_preconditioner_pairs", []
            )
        }
        if (
            ("gmres", "amg") not in advertised_pairs
            or "hypre_native_session" not in card.available_backends
        ):
            reason = "native_fixed_default_gmres_amg_not_in_effective_legal_space"
            return FormalProposalResult(
                status="not_applicable",
                proposal=None,
                raw_text_sha256=hashlib.sha256(reason.encode("ascii")).hexdigest(),
                error_message=reason,
                proposal_origin="deterministic_control",
            )
        configuration = normalize_configuration(
            {
                "solver": {
                    "method": "gmres",
                    "max_iter": 1000,
                    "krylov_dim": 30,
                },
                "preconditioner": {"family": "amg", "amg": {}},
            },
            trusted_spd=False,
        )
        payload = {
            "kind": "action",
            "action": {
                "execution_platform": NATIVE_EXECUTION_PLATFORM,
                "backend": "hypre_native_session",
                "configuration": configuration,
            },
            "lifecycle": {
                "initial_guess": "zero",
                "setup_operation": "build",
                "rhs_per_setup": card.rhs_count,
                # HYPRE reuses one setup across the batch but applies scalar RHSs.
                "native_rhs_block_size": 1,
            },
        }
        return parse_formal_proposal(
            json.dumps(payload, sort_keys=True),
            proposal_origin="deterministic_control",
        )


@dataclass
class AnchoredCostAwareProposer:
    """Charge a fixed GMRES/no-PC anchor, then delegate only when search can matter.

    The anchor is part of the trusted-execution budget. It is not a hidden
    rescue action and never consumes live-provider tokens. Subsequent provider
    calls are skipped only after a verified incumbent when even an impossible
    zero-cost replacement could not amortize the prespecified development-pilot
    estimate of the next provider plus execution overhead. This is an empirical
    stopping rule, not a mathematical lower-bound guarantee.
    """

    delegate: FormalProposer
    anchor: FormalProposer | None = None
    index: int = 0

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        if self.index == 0:
            self.index += 1
            anchored = (
                self.anchor.propose(card)
                if self.anchor is not None
                else _response(
                    card,
                    solver="gmres",
                    preconditioner="none",
                    restart=40,
                    maxiter=1000,
                )
            )
            return anchored.model_copy(update={"proposal_origin": "deterministic_anchor"})
        self.index += 1
        if _estimated_amortized_cost_stop(card):
            return parse_formal_proposal(
                '{"kind":"stop","action":null,"lifecycle":null}',
                proposal_origin="deterministic_control",
            )
        return self.delegate.propose(card)


@dataclass
class ExpertRuleProposer:
    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        pairs = _structure_compatible_pairs(card)
        preferences = (
            [("cg", "jacobi"), ("cg", "none"), ("cg", "pyamg_sa")]
            if card.spd_confidence == "high"
            else [("gmres", "ilu"), ("gmres", "none"), ("bicgstab", "ilu")]
        )
        for pair in preferences:
            if pair in pairs:
                return _response(card, solver=pair[0], preconditioner=pair[1])
        if not pairs:
            return _invalid_control_response("expert_rules_has_no_structure_compatible_action")
        solver, preconditioner = pairs[0]
        return _response(card, solver=solver, preconditioner=preconditioner)


@dataclass
class NativeFixedExpertPortfolioProposer:
    """Frozen three-action native expert used by the advisor C3 control.

    This is deliberately a portfolio rather than a one-shot heuristic.  It
    receives no execution feedback and never changes order after a success:
    C3 compares resource-aware adaptation against three prespecified native
    candidates under the same three trusted-execution slots.
    """

    index: int = 0

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        legal_pairs = {
            (str(pair[0]), str(pair[1]))
            for pair in card.action_capabilities.get(
                "solver_preconditioner_pairs", []
            )
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        native = (
            card.action_capabilities.get("execution_platform")
            == NATIVE_EXECUTION_PLATFORM
        )
        if not native:
            return _invalid_control_response(
                "native_fixed_expert_requires_native_execution_platform"
            )
        spd = ("pcg", "amg") in legal_pairs
        if self.index == 0:
            branch = ("pcg", "amg", None) if spd else ("gmres", "ilu", 0)
        elif self.index == 1:
            branch = ("gmres", "ilu", 1 if spd else 2)
        elif self.index == 2:
            self.index += 1
            if (
                ("direct", "none") not in legal_pairs
                or "superlu_serial_session" not in card.available_backends
            ):
                return _invalid_control_response(
                    "native_fixed_expert_direct_member_not_legal"
                )
            return parse_formal_proposal(
                json.dumps(
                    {
                        "kind": "action",
                        "action": {
                            "execution_platform": NATIVE_EXECUTION_PLATFORM,
                            "backend": "superlu_serial_session",
                            "configuration": {
                                "column_ordering": "colamd",
                                "equilibration": True,
                                "symmetric_mode": False,
                                "diagonal_pivot_threshold": 1.0,
                            },
                        },
                        "lifecycle": {
                            "initial_guess": "not_applicable",
                            "setup_operation": "build",
                            "rhs_per_setup": card.rhs_count,
                            "native_rhs_block_size": card.rhs_count,
                        },
                    },
                    sort_keys=True,
                ),
                proposal_origin="deterministic_control",
            )
        else:
            return parse_formal_proposal(
                '{"kind":"stop","action":null,"lifecycle":null}',
                proposal_origin="deterministic_control",
            )
        self.index += 1
        solver, preconditioner, fill_level = branch
        if (
            (solver, preconditioner) not in legal_pairs
            or "hypre_native_session" not in card.available_backends
        ):
            return _invalid_control_response(
                f"native_fixed_expert_branch_not_legal:{solver}:{preconditioner}"
            )
        preconditioner_config: dict[str, Any] = {"family": preconditioner}
        if preconditioner == "amg":
            preconditioner_config["amg"] = {}
        elif preconditioner == "ilu":
            preconditioner_config["ilu"] = {
                "type": "bj-iluk",
                "fill_level": fill_level,
                "reordering": 1,
                "tri_solve": 1,
            }
        solver_config: dict[str, Any] = {
            "method": solver,
            "max_iter": 1000,
        }
        if solver in {"gmres", "fgmres"}:
            solver_config["krylov_dim"] = 50
        configuration = normalize_configuration(
            {
                "solver": solver_config,
                "preconditioner": preconditioner_config,
            },
            trusted_spd=spd,
        )
        return parse_formal_proposal(
            json.dumps(
                {
                    "kind": "action",
                    "action": {
                        "execution_platform": NATIVE_EXECUTION_PLATFORM,
                        "backend": "hypre_native_session",
                        "configuration": configuration,
                    },
                    "lifecycle": {
                        "initial_guess": "zero",
                        "setup_operation": "build",
                        "rhs_per_setup": card.rhs_count,
                        "native_rhs_block_size": 1,
                    },
                },
                sort_keys=True,
            ),
            proposal_origin="deterministic_control",
        )


@dataclass
class RandomLegalProposer:
    seed: int
    index: int = 0
    seen_action_hashes: set[str] = field(default_factory=set)

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        pairs = _structure_compatible_pairs(card)
        if not pairs:
            return _invalid_control_response("random_legal_has_no_structure_compatible_action")
        result = None
        for retry in range(64):
            rng = random.Random((self.seed + 1) * 1_000_003 + self.index * 997 + retry)
            solver, preconditioner = rng.choice(pairs)
            restart = (
                rng.choice([20, 40, 80, 120])
                if solver in {"gmres", "fgmres", "lgmres"}
                else None
            )
            maxiter = None if solver == "direct" else rng.choice([200, 500, 1000, 2000])
            scaling_choices = list(
                dict(card.action_capabilities.get("scaling") or {}).get("enum") or ["none"]
            )
            result = _response(
                card,
                solver=solver,
                preconditioner=preconditioner,
                restart=restart,
                maxiter=maxiter,
                scaling=str(rng.choice(scaling_choices)),
                preconditioner_options=_random_preconditioner_options(preconditioner, rng),
            )
            if result.proposal is None:
                continue
            action_hash = result.raw_text_sha256
            if action_hash not in self.seen_action_hashes:
                self.seen_action_hashes.add(action_hash)
                self.index += 1
                return result
        self.index += 1
        return result or _invalid_control_response("random_legal_generation_failed")


def _random_preconditioner_options(
    preconditioner: str,
    rng: random.Random,
) -> dict[str, Any]:
    if preconditioner == "ilu":
        return {
            "drop_tol": rng.choice([1e-2, 1e-3, 1e-4, 1e-5]),
            "fill_factor": rng.choice([2.0, 5.0, 10.0, 20.0]),
            "drop_rule": rng.choice(["basic", "basic,area", "dynamic"]),
            "permc_spec": rng.choice(["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"]),
            "diag_pivot_thresh": rng.choice([0.0, 0.1, 1.0]),
        }
    if preconditioner == "ilu_k":
        return {"level_of_fill": rng.choice([0, 1, 2, 3, 4]), "permc_spec": "NATURAL"}
    if preconditioner == "pyamg_sa":
        return {
            "amg_cycle": rng.choice(["V", "W", "F"]),
            "amg_max_levels": rng.choice([5, 10, 20]),
            "amg_max_coarse": rng.choice([10, 25, 50]),
            "amg_strength": rng.choice(["symmetric", "classical", "evolution"]),
            "amg_aggregate": rng.choice(["standard", "naive"]),
            "amg_smooth": rng.choice(["jacobi", "energy"]),
            "amg_smoother": rng.choice(["jacobi", "gauss_seidel"]),
        }
    return {}


def _structure_compatible_pairs(card: PublicWorkloadCard) -> list[tuple[str, str]]:
    raw_pairs = card.action_capabilities.get("solver_preconditioner_pairs", [])
    pairs = [
        (str(pair[0]), str(pair[1]))
        for pair in raw_pairs
        if isinstance(pair, list) and len(pair) == 2
    ]
    symmetry_known = card.symmetry_error is not None and math.isfinite(card.symmetry_error)
    compatible = []
    for solver, preconditioner in pairs:
        if solver == "cg" and (
            card.spd_confidence != "high"
            or not symmetry_known
            or float(card.symmetry_error) > 1e-10
        ):
            continue
        if solver == "minres" and (
            not symmetry_known or float(card.symmetry_error) > 1e-10
        ):
            continue
        if preconditioner == "jacobi" and card.zero_diagonal_count > 0:
            continue
        if preconditioner == "pyamg_sa" and card.spd_confidence == "low":
            continue
        compatible.append((solver, preconditioner))
    return compatible


def _invalid_control_response(message: str) -> FormalProposalResult:
    return parse_formal_proposal(
        json.dumps({"control_error": message}, sort_keys=True),
        proposal_origin="deterministic_control",
    )


def _estimated_amortized_cost_stop(card: PublicWorkloadCard) -> bool:
    if card.search_stopping_rule != "estimated_amortized_cost":
        return False
    accepted_costs = []
    for entry in card.public_history:
        feedback = dict(entry.get("feedback") or {})
        if not bool(feedback.get("accepted", entry.get("accepted", False))):
            continue
        components = [
            feedback.get("preprocess_time_sec"),
            feedback.get("setup_time_sec"),
            feedback.get("solve_time_sec"),
            feedback.get("verify_time_sec"),
        ]
        if any(value is None for value in components):
            continue
        accepted_costs.append(sum(float(value) for value in components))
    if not accepted_costs:
        return False
    incumbent_cost = min(accepted_costs)
    maximum_possible_future_savings = incumbent_cost * card.deployment_repetitions
    next_search_cost_estimate = (
        card.next_provider_overhead_estimate_sec + card.next_execution_overhead_estimate_sec
    )
    return maximum_possible_future_savings <= next_search_cost_estimate

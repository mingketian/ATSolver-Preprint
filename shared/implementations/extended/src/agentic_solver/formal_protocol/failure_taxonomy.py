"""Stable failure categories for formal ledgers and paper reporting.

Fine-grained backend labels remain authoritative diagnostic evidence.  These
helpers add a deterministic reporting projection without changing acceptance,
diagnosis, or runtime control flow.
"""

from __future__ import annotations

from typing import Literal


FailureCategory = Literal[
    "proposal_schema",
    "gate",
    "setup",
    "solve",
    "timeout",
    "memory",
    "verification",
    "coverage",
    "stop",
    "infrastructure",
]

FAILURE_CATEGORIES: tuple[FailureCategory, ...] = (
    "proposal_schema",
    "gate",
    "setup",
    "solve",
    "timeout",
    "memory",
    "verification",
    "coverage",
    "stop",
    "infrastructure",
)


# One taxonomy, shared with ``failure_attribution_ledger.failure_class`` produced
# by scripts/compare_final_core_systems.py for the seven-system panel. That
# script can only classify units where all seven core systems ran, so the
# mechanism campaigns that carry the primary RQ1/RQ2/RQ3 claims need the same
# attribution computed from their own matched arms. The values are identical so
# the two paths are directly comparable; the two extra states below express
# outcomes the seven-system ledger has no row for.
WorkloadFailureClass = Literal[
    "SATISFIED",
    "NOT_APPLICABLE",
    "MATHEMATICAL_OR_CONTRACT_INFEASIBLE",
    "ACTION_SPACE_FEASIBILITY_UNPROVEN",
    "CONFIRMED_MODEL_SEARCH_FAILURE",
    "INFRASTRUCTURE_INCIDENT",
]

# The classes an unsuccessful workload can take, in reporting order.
UNSUCCESSFUL_FAILURE_CLASSES: tuple[WorkloadFailureClass, ...] = (
    "MATHEMATICAL_OR_CONTRACT_INFEASIBLE",
    "ACTION_SPACE_FEASIBILITY_UNPROVEN",
    "CONFIRMED_MODEL_SEARCH_FAILURE",
    "INFRASTRUCTURE_INCIDENT",
)


def workload_failure_class(
    *,
    satisfied: bool,
    applicable: bool,
    infrastructure_failure: bool,
    certified_infeasible: bool,
    matched_witness_available: bool,
) -> WorkloadFailureClass:
    """Attribute one workload outcome to its evidence-bounded class.

    This axis answers a different question from ``FailureCategory``. The category
    says *where* a run stopped (schema, gate, solve, timeout); this says *what
    the evidence licenses us to conclude* about the policy:

    ``MATHEMATICAL_OR_CONTRACT_INFEASIBLE``
        A trusted certificate -- currently an inconsistent right-hand side --
        proves the contract cannot be satisfied. Nothing is attributable to the
        policy; stopping here is the correct behaviour.
    ``CONFIRMED_MODEL_SEARCH_FAILURE``
        Some matched arm on the same contract returned a verifier-accepted
        solution, so the contract is demonstrably satisfiable inside the frozen
        action domain, and this policy did not find one inside its budget.
    ``ACTION_SPACE_FEASIBILITY_UNPROVEN``
        Neither a certificate nor a matched witness exists. Deliberately not
        attributed to the policy: absence of a witness is not proof of
        infeasibility, and no post-hoc reasoning may promote this class.
    ``INFRASTRUCTURE_INCIDENT``
        The run lost its own evidence. Reported separately and never relabelled
        as a solver failure, so it outranks every other unsuccessful class.

    ``SATISFIED`` and ``NOT_APPLICABLE`` carry no attribution; they exist so the
    column partitions every row and its counts sum to the run count.
    """

    if satisfied:
        return "SATISFIED"
    if not applicable:
        return "NOT_APPLICABLE"
    if infrastructure_failure:
        return "INFRASTRUCTURE_INCIDENT"
    if certified_infeasible:
        return "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"
    if matched_witness_available:
        return "CONFIRMED_MODEL_SEARCH_FAILURE"
    return "ACTION_SPACE_FEASIBILITY_UNPROVEN"


def proposal_failure_category(terminal_outcome: str) -> FailureCategory | None:
    """Map one charged proposal outcome to the frozen reporting taxonomy."""

    outcome = _normalized(terminal_outcome)
    if outcome == "authorized":
        return None
    if outcome == "malformed":
        return "proposal_schema"
    if outcome == "provider_failed":
        return "infrastructure"
    if outcome in {"illegal", "duplicate", "unaffordable"}:
        return "gate"
    if outcome in {"stop", "execution_budget_exhausted"}:
        return "stop"
    raise ValueError(f"unregistered proposal terminal outcome: {terminal_outcome!r}")


def execution_failure_category(
    *,
    accepted: bool,
    failure_label: str | None,
    failure_stage: str | None = None,
    action_worker_timed_out: bool = False,
    action_worker_exitcode: int | None = None,
) -> FailureCategory | None:
    """Map one trusted execution failure while retaining its original label/stage."""

    if accepted:
        return None
    label = _normalized(failure_label)
    stage = _normalized(failure_stage)

    if action_worker_timed_out or _contains_any(
        label,
        ("timeout", "deadline"),
    ):
        return "timeout"
    if _contains_any(
        label,
        ("memory", "oom", "out_of_memory", "peak_rss", "retained_rss"),
    ):
        return "memory"
    if (
        action_worker_exitcode not in {None, 0}
        or _contains_any(
            label,
            (
                "action_worker",
                "worker_infrastructure",
                "native_action_crash",
                "dependency_missing",
                "infrastructure",
            ),
        )
    ):
        return "infrastructure"
    if "coverage" in label or "coverage" in stage:
        return "coverage"
    if _contains_any(
        label,
        (
            "true_residual",
            "verification",
            "non_finite",
            "missing_solution",
            "assumption_mismatch",
            "residual_mismatch",
        ),
    ) or _contains_any(stage, ("accuracy_verification", "verification", "verify")):
        return "verification"
    if _contains_any(
        label,
        ("preconditioner", "setup", "factorization", "lifecycle_transition"),
    ) or _contains_any(stage, ("execution_setup", "setup")):
        return "setup"
    if _contains_any(
        label,
        ("illegal", "gate_rejection", "invalid_workflow", "policy_validation"),
    ) or _contains_any(stage, ("policy_validation", "proposal_validation", "applicability")):
        return "gate"
    if _contains_any(
        label,
        ("stop", "abstention", "budget_exhausted"),
    ) or stage == "policy_stop":
        return "stop"
    if _contains_any(
        label,
        ("proposal_grammar", "provider_call", "malformed", "schema"),
    ) or _contains_any(stage, ("proposal_grammar", "proposal_parsing")):
        return "proposal_schema"
    if stage == "resource_contract":
        # Resource labels are classified above; an untyped resource failure is
        # conservatively an infrastructure-observability failure.
        return "infrastructure"
    return "solve"


def terminal_failure_category(
    terminal_outcome: str,
    *,
    infrastructure_failure: bool = False,
) -> FailureCategory | None:
    """Classify run termination separately from proposal/execution event counts."""

    if infrastructure_failure:
        return "infrastructure"
    outcome = _normalized(terminal_outcome)
    if outcome in {"accepted", "not_applicable"}:
        return None
    if outcome == "proposal_invalid":
        return "proposal_schema"
    if outcome in {"proposal_illegal", "proposal_duplicate", "proposal_unaffordable"}:
        return "gate"
    if outcome in {"stopped", "budget_exhausted"}:
        return "stop"
    if outcome == "provider_failed":
        return "infrastructure"
    if outcome == "workload_deadline_exceeded":
        return "timeout"
    if outcome == "verification_failed":
        return "verification"
    if outcome == "execution_failed":
        return "solve"
    raise ValueError(f"unregistered run terminal outcome: {terminal_outcome!r}")


def _normalized(value: str | None) -> str:
    return str(value or "").strip().lower()


def _contains_any(value: str, fragments: tuple[str, ...]) -> bool:
    return any(fragment in value for fragment in fragments)

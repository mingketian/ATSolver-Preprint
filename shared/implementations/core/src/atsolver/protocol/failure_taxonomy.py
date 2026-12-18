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


def proposal_failure_category(terminal_outcome: str) -> FailureCategory | None:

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
    if action_worker_exitcode not in {None, 0} or _contains_any(
        label,
        (
            "action_worker",
            "worker_infrastructure",
            "native_action_crash",
            "dependency_missing",
            "infrastructure",
        ),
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
    if (
        _contains_any(
            label,
            ("stop", "abstention", "budget_exhausted"),
        )
        or stage == "policy_stop"
    ):
        return "stop"
    if _contains_any(
        label,
        ("proposal_grammar", "provider_call", "malformed", "schema"),
    ) or _contains_any(stage, ("proposal_grammar", "proposal_parsing")):
        return "proposal_schema"
    if stage == "resource_contract":
        return "infrastructure"
    return "solve"


def _normalized(value: str | None) -> str:
    return str(value or "").strip().lower()


def _contains_any(value: str, fragments: tuple[str, ...]) -> bool:
    return any(fragment in value for fragment in fragments)

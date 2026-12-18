"""Fixed-parent feedback interventions for the paper's F2 causal experiment."""

from __future__ import annotations

import json
import math
from typing import Any

from agentic_solver.formal_protocol.action_identity import action_branch_key
from agentic_solver.formal_protocol.schemas import (
    FeedbackArm,
    FeedbackPayload,
    FormalActionProposal,
)

STRUCTURED_ALLOWLIST = (
    "accepted",
    "failure_label",
    "true_relative_residual",
    "residual_ratio_to_target",
    "iterations",
    "residual_history_length",
    "initial_true_residual",
    "best_true_residual",
    "residual_reduction_factor",
    "tail_log10_residual_slope",
    "convergence_pattern",
    "matvec_count",
    "preconditioner_apply_count",
    "factor_nnz",
    "fill_ratio",
    "preprocess_time_sec",
    "setup_time_sec",
    "solve_time_sec",
    "verify_time_sec",
    "peak_rss_bytes",
    "failure_stage",
    "achieved_coverage",
    "required_coverage",
    "coverage_denominator_weight",
    "coverage_excluded_weight",
    "diagnosis_category",
    "revision_priority_1",
    "revision_priority_2",
    "stop_recommended",
    "policy_violation",
)

SCALAR_ALLOWLIST = (
    "accepted",
    "true_relative_residual",
    "achieved_coverage",
    "runtime_sec",
    "peak_rss_bytes",
)

_CATEGORICAL_WIDTH = 40
_NUMERIC_WIDTH = 24


def build_feedback_payload(
    *,
    arm: FeedbackArm,
    parent_artifact_sha256: str,
    parent_action_sha256: str,
    parent_outcome_sha256: str,
    public_result: dict[str, Any],
    placebo_result: dict[str, Any] | None = None,
) -> FeedbackPayload:
    """Build an arm-specific payload without exposing private traces or hidden oracle data."""
    if arm == "none":
        payload: dict[str, Any] = {}
        placebo_hash = None
    elif arm == "scalar":
        payload = project_scalar_feedback(public_result)
        placebo_hash = None
    else:
        source = placebo_result if arm == "placebo_structured" else public_result
        if source is None:
            raise ValueError("placebo_structured feedback requires placebo_result")
        payload = _balanced_structured_payload(source)
        placebo_hash = str(source.get("source_sha256")) if arm == "placebo_structured" else None
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return FeedbackPayload(
        arm=arm,
        parent_artifact_sha256=parent_artifact_sha256,
        parent_action_sha256=parent_action_sha256,
        parent_outcome_sha256=parent_outcome_sha256,
        payload=payload,
        serialized_length=len(serialized),
        field_names=sorted(payload),
        placebo_source_sha256=placebo_hash,
    )


def project_scalar_feedback(public_result: dict[str, Any]) -> dict[str, Any]:
    """Return the frozen scalar outcome projection shared by RQ1 and RQ2.

    The scalar arm receives measured outcome magnitudes but no failure label,
    diagnosis, repair axis, residual history, or private numerical state.
    Runtime is the sum of the public preprocessing, setup, solve, and verifier
    phases so the projection has identical semantics across native and Python
    trusted workers.
    """

    runtime_terms = (
        _optional_finite_number(public_result.get("preprocess_time_sec")),
        _optional_finite_number(public_result.get("setup_time_sec")),
        _optional_finite_number(public_result.get("solve_time_sec")),
        _optional_finite_number(public_result.get("verify_time_sec")),
    )
    observed_runtime_terms = [value for value in runtime_terms if value is not None]
    payload = {
        "accepted": bool(public_result.get("accepted", False)),
        "true_relative_residual": _optional_finite_number(
            public_result.get("true_relative_residual")
        ),
        "achieved_coverage": _optional_finite_number(
            public_result.get("achieved_coverage")
        ),
        "runtime_sec": (
            sum(observed_runtime_terms) if observed_runtime_terms else None
        ),
        "peak_rss_bytes": _optional_nonnegative_int(
            public_result.get("peak_rss_bytes")
        ),
    }
    if tuple(payload) != SCALAR_ALLOWLIST:
        raise AssertionError("scalar feedback schema drift")
    return payload


def validate_feedback_balance(
    payloads: list[FeedbackPayload], *, max_structured_length_delta: int = 32
) -> list[str]:
    """Return integrity violations that would invalidate the F2 structured-feedback contrast."""
    violations: list[str] = []
    parent_bindings = {
        (
            payload.parent_artifact_sha256,
            payload.parent_action_sha256,
            payload.parent_outcome_sha256,
        )
        for payload in payloads
    }
    if len(parent_bindings) != 1:
        violations.append("fixed_parent_violation")
    by_arm = {payload.arm: payload for payload in payloads}
    required = {"none", "scalar", "structured", "placebo_structured"}
    if set(by_arm) != required:
        violations.append("missing_feedback_arm")
        return violations
    structured = by_arm["structured"]
    placebo = by_arm["placebo_structured"]
    if structured.field_names != placebo.field_names:
        violations.append("structured_schema_mismatch")
    if abs(structured.serialized_length - placebo.serialized_length) > max_structured_length_delta:
        violations.append("structured_payload_length_imbalance")
    if placebo.placebo_source_sha256 is None:
        violations.append("placebo_provenance_missing")
    return violations


def diagnosis_relevant_action_change(
    *,
    parent: FormalActionProposal,
    child: FormalActionProposal,
    trusted_parent_outcome: dict[str, Any],
) -> bool:
    """Whether a child changes an axis supported by the trusted parent diagnosis.

    This is a secondary descriptive endpoint. It never authorizes an action and
    never changes the child policy or the primary acceptance estimand.
    """

    parent_payload = parent.model_dump(mode="json", exclude_none=True)
    child_payload = child.model_dump(mode="json", exclude_none=True)
    changed = _changed_paths(parent_payload, child_payload)
    if not changed:
        return False
    category = str(trusted_parent_outcome.get("diagnosis_category") or "")
    prefixes_by_category = {
        "proposal_duplication": ("action", "lifecycle"),
        "policy_incompatibility": ("action", "lifecycle"),
        "setup_failure": (
            "action.solver",
            "action.preconditioner",
            "action.preconditioner_options",
            "action.configuration.preconditioner",
            "lifecycle.setup_operation",
        ),
        "convergence_or_time_failure": (
            "action.solver",
            "action.preconditioner",
            "action.restart",
            "action.maxiter",
            "action.preconditioner_options",
            "action.configuration",
            "action.scaling",
            "lifecycle",
        ),
        "numerical_accuracy_failure": (
            "action.solver",
            "action.preconditioner",
            "action.restart",
            "action.maxiter",
            "action.preconditioner_options",
            "action.configuration",
            "action.scaling",
        ),
        "method_structure_mismatch": (
            "action.solver",
            "action.preconditioner",
            "action.configuration.solver",
            "action.configuration.preconditioner",
        ),
        "memory_pressure": (
            "action.preconditioner",
            "action.restart",
            "action.maxiter",
            "action.preconditioner_options",
            "action.configuration.preconditioner",
            "lifecycle",
        ),
        "execution_runtime_failure": (
            "action.solver",
            "action.preconditioner",
            "action.backend",
            "action.configuration.solver",
            "action.configuration.preconditioner",
            "lifecycle",
        ),
        "member_coverage_shortfall": ("action", "lifecycle"),
        "sequence_coverage_shortfall": ("action", "lifecycle"),
        "contract_satisfied": ("action", "lifecycle"),
        "unclassified_trusted_failure": ("action", "lifecycle"),
    }
    prefixes = prefixes_by_category.get(category, ("action", "lifecycle"))
    return any(
        path == prefix or path.startswith(f"{prefix}.")
        for path in changed
        for prefix in prefixes
    )


def action_branch_changed(
    parent: FormalActionProposal,
    child: FormalActionProposal,
) -> bool:
    """Return whether the solver--preconditioner branch changed."""

    if parent.action is None or child.action is None:
        return False
    return action_branch_key(parent.action) != action_branch_key(child.action)


def _changed_paths(parent: Any, child: Any, prefix: str = "") -> set[str]:
    if isinstance(parent, dict) and isinstance(child, dict):
        paths: set[str] = set()
        for key in set(parent) | set(child):
            path = f"{prefix}.{key}" if prefix else str(key)
            paths.update(_changed_paths(parent.get(key), child.get(key), path))
        return paths
    return set() if parent == child else {prefix}


def _balanced_structured_payload(source: dict[str, Any]) -> dict[str, str]:
    """Encode both structured arms with identical field and byte widths.

    Fixed-width public values prevent the model from identifying the placebo arm
    from JSON length alone while retaining the feedback semantics.
    """
    payload: dict[str, str] = {}
    for key in STRUCTURED_ALLOWLIST:
        value = source.get(key)
        if key == "accepted":
            payload[key] = ("true" if bool(value) else "false").ljust(_CATEGORICAL_WIDTH)
        elif key in {
            "failure_label",
            "failure_stage",
            "convergence_pattern",
            "diagnosis_category",
            "revision_priority_1",
            "revision_priority_2",
            "stop_recommended",
            "policy_violation",
        }:
            payload[key] = _fixed_text(value, _CATEGORICAL_WIDTH)
        else:
            payload[key] = _fixed_number(value)
    return payload


def _fixed_text(value: Any, width: int) -> str:
    text = "NA" if value is None else str(value)
    return text[:width].ljust(width)


def _fixed_number(value: Any) -> str:
    if value is None:
        return "NA".ljust(_NUMERIC_WIDTH)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _fixed_text(value, _NUMERIC_WIDTH)
    if not math.isfinite(number):
        return _fixed_text(str(number), _NUMERIC_WIDTH)
    return f"{number:+.12e}".ljust(_NUMERIC_WIDTH)


def _optional_finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def _optional_nonnegative_int(value: Any) -> int | None:
    number = _optional_finite_number(value)
    if number is None or not number.is_integer():
        return None
    return int(number)

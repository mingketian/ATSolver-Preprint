"""Trusted weighted-coverage and missing-result semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence


MissingResultRule = Literal["failure", "exclude_with_reason"]


@dataclass(frozen=True)
class WeightedCoverage:
    achieved: float
    accepted_weight: float
    denominator_weight: float
    excluded_weight: float
    accepted_member_count: int
    required_member_count: int
    excluded_member_count: int


def compute_weighted_coverage(
    *,
    accepted: Sequence[bool],
    weights: Sequence[float] | None,
    missing_reasons: Sequence[str | None] | None,
    missing_result_rule: MissingResultRule,
) -> WeightedCoverage:
    """Apply the frozen coverage equation without conditioning on solver success.

    Numerical failures, timeouts, crashes, and absent solutions remain failures.
    Exclusion is permitted only when a non-empty reason was prespecified in the
    trusted workload description and the contract explicitly selected
    ``exclude_with_reason``.
    """

    member_count = len(accepted)
    resolved_weights = [1.0] * member_count if weights is None else [float(value) for value in weights]
    reasons = [None] * member_count if missing_reasons is None else list(missing_reasons)
    if len(resolved_weights) != member_count:
        raise ValueError("coverage weights must align one-to-one with workload members")
    if len(reasons) != member_count:
        raise ValueError("missing-result reasons must align one-to-one with workload members")
    if any(not math.isfinite(value) or value < 0.0 for value in resolved_weights):
        raise ValueError("coverage weights must be finite and nonnegative")
    if sum(resolved_weights) <= 0.0:
        raise ValueError("coverage weights must have a positive total")

    denominator = 0.0
    accepted_weight = 0.0
    excluded_weight = 0.0
    accepted_count = 0
    excluded_count = 0
    required_count = 0
    for was_accepted, weight, reason in zip(accepted, resolved_weights, reasons, strict=True):
        excluded = missing_result_rule == "exclude_with_reason" and bool(str(reason or "").strip())
        if excluded:
            excluded_count += 1
            excluded_weight += weight
            continue
        required_count += 1
        denominator += weight
        if was_accepted:
            accepted_count += 1
            accepted_weight += weight

    if denominator <= 0.0:
        raise ValueError("coverage denominator is zero after applying the frozen missing-result rule")
    return WeightedCoverage(
        achieved=accepted_weight / denominator,
        accepted_weight=accepted_weight,
        denominator_weight=denominator,
        excluded_weight=excluded_weight,
        accepted_member_count=accepted_count,
        required_member_count=required_count,
        excluded_member_count=excluded_count,
    )

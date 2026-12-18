"""Trusted identity-free summaries for multi-member formal workloads."""

from __future__ import annotations

from collections import Counter

import numpy as np

from agentic_solver.formal_protocol.fingerprints import sparse_matrix_fingerprint


def build_public_workload_summary(cases, profiles) -> dict:
    transition_summary = build_operator_transition_summary(cases)
    condition_values = [
        float(profile.condition_estimate)
        for profile in profiles
        if profile.condition_estimate is not None and np.isfinite(profile.condition_estimate)
    ]
    return {
        "member_count": len(cases),
        **transition_summary,
        "spd_confidence_counts": dict(sorted(Counter(profile.spd_confidence for profile in profiles).items())),
        "zero_diagonal_member_count": sum(int(profile.zero_diagonal_count or 0) > 0 for profile in profiles),
        "condition_estimate_min": min(condition_values) if condition_values else None,
        "condition_estimate_max": max(condition_values) if condition_values else None,
    }


def build_operator_transition_summary(cases) -> dict:
    """Return an outcome-blind summary of consecutive operator transitions."""

    fingerprints = [sparse_matrix_fingerprint(case.A) for case in cases]
    transition_strata: Counter[str] = Counter()
    for previous, current, previous_hash, current_hash in zip(
        cases[:-1], cases[1:], fingerprints[:-1], fingerprints[1:], strict=True
    ):
        if previous_hash == current_hash:
            transition_strata["identical_operator"] += 1
            continue
        transition_strata[_change_stratum(previous.A, current.A)] += 1
    identical = transition_strata["identical_operator"]
    return {
        "dimension_consistent": len({tuple(case.A.shape) for case in cases}) == 1,
        "identical_operator_transition_count": identical,
        "changed_operator_transition_count": max(0, len(cases) - 1 - identical),
        "operator_change_strata": dict(sorted(transition_strata.items())),
    }


def _change_stratum(previous, current) -> str:
    if previous.shape != current.shape:
        return "dimension_change"
    try:
        delta = previous - current
        delta_norm = float(np.sqrt(delta.multiply(delta).sum())) if hasattr(delta, "multiply") else float(np.linalg.norm(delta))
        base_norm = float(
            np.sqrt(previous.multiply(previous).sum())
            if hasattr(previous, "multiply")
            else np.linalg.norm(previous)
        )
        relative = delta_norm / max(base_norm, float(np.finfo(float).eps))
    except Exception:
        return "changed_unquantified"
    if relative <= 1e-3:
        return "small_change"
    if relative <= 1e-1:
        return "moderate_change"
    return "large_change"

from __future__ import annotations

import math
from typing import Any


SCALAR_ALLOWLIST = (
    "accepted",
    "true_relative_residual",
    "achieved_coverage",
    "runtime_sec",
    "peak_rss_bytes",
)


def project_scalar_feedback(public_result: dict[str, Any]) -> dict[str, Any]:

    runtime_terms = (
        _optional_finite_number(public_result.get("preprocess_time_sec")),
        _optional_finite_number(public_result.get("setup_time_sec")),
        _optional_finite_number(public_result.get("solve_time_sec")),
        _optional_finite_number(public_result.get("verify_time_sec")),
    )
    observed_runtime_terms = [value for value in runtime_terms if value is not None]
    payload = {
        "accepted": bool(public_result.get("accepted", False)),
        "true_relative_residual": _optional_finite_number(public_result.get("true_relative_residual")),
        "achieved_coverage": _optional_finite_number(public_result.get("achieved_coverage")),
        "runtime_sec": (sum(observed_runtime_terms) if observed_runtime_terms else None),
        "peak_rss_bytes": _optional_nonnegative_int(public_result.get("peak_rss_bytes")),
    }
    if tuple(payload) != SCALAR_ALLOWLIST:
        raise AssertionError("scalar feedback schema drift")
    return payload


def _changed_paths(parent: Any, child: Any, prefix: str = "") -> set[str]:
    if isinstance(parent, dict) and isinstance(child, dict):
        paths: set[str] = set()
        for key in set(parent) | set(child):
            path = f"{prefix}.{key}" if prefix else str(key)
            paths.update(_changed_paths(parent.get(key), child.get(key), path))
        return paths
    return set() if parent == child else {prefix}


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

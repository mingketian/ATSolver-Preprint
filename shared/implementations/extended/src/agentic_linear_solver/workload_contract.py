"""Pure contracts for workload-scoped sparse solver sessions.

This module deliberately has no solver imports.  It defines the immutable
workload description, the exact model action envelope, and the public card
projection shared by one-shot and group-by-group policies.  Numerical objects,
paths, and fingerprints never enter the public card.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


WORKLOAD_DESCRIPTOR_SCHEMA = "autopcg-workload-descriptor-v1"
WORKLOAD_ACTION_SCHEMA = "autopcg-workload-action-v1"
WORKLOAD_CARD_SCHEMA = "autopcg-workload-card-v1"
WORKLOAD_RECEIPT_SCHEMA = "autopcg-workload-receipt-v1"
PUBLIC_PROBLEM_SCHEMA = "autopcg-public-problem-card-v1"

_HASH = re.compile(r"[0-9a-f]{64}")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_EXECUTE_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "rhs_selector",
        "decision_scope",
        "solver",
        "lifecycle",
    }
)
_STOP_KEYS = frozenset({"schema_version", "kind"})
_COUNT_SCOPE_KEYS = frozenset({"mode", "rhs_count"})
_UNTIL_EOS_SCOPE_KEYS = frozenset({"mode"})
_SOLVER_KEYS = frozenset({"backend", "configuration"})
_LIFECYCLE_KEYS = frozenset(
    {
        "setup_operation",
        "rhs_per_setup",
        "native_rhs_block_size",
        "initial_guess",
    }
)
RHS_SELECTORS = frozenset(
    {"pending_in_order", "failed_in_order", "unsatisfied_in_order"}
)
SETUP_OPERATIONS = frozenset({"build", "reuse", "rebuild"})


class WorkloadContractError(ValueError):
    """Raised when trusted workload data or an untrusted action is invalid."""


def canonical_json(value: Any) -> str:
    """Return the one JSON encoding used for contract identities."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise WorkloadContractError("value is not finite canonical JSON") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def _detached_json(value: Any, *, label: str) -> Any:
    try:
        encoded = canonical_json(value)
        return json.loads(encoded)
    except (TypeError, ValueError, WorkloadContractError) as exc:
        raise WorkloadContractError(f"{label} must be finite JSON") from exc


def _exact_object(
    value: Any, *, keys: frozenset[str], label: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise WorkloadContractError(f"{label} must be a string-keyed object")
    raw = dict(value)
    if set(raw) != keys:
        missing = sorted(keys - set(raw))
        unknown = sorted(set(raw) - keys)
        raise WorkloadContractError(
            f"{label} has missing keys {missing!r} and unknown keys {unknown!r}"
        )
    return raw


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WorkloadContractError(f"{label} must be a positive integer")
    return int(value)


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WorkloadContractError(f"{label} must be a nonnegative integer")
    return int(value)


def _positive_float_or_none(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadContractError(f"{label} must be a positive number or null")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise WorkloadContractError(f"{label} must be finite and positive")
    return result


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkloadContractError(f"{label} must be a nonnegative number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise WorkloadContractError(f"{label} must be finite and nonnegative")
    return result


def _require_hash(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise WorkloadContractError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _safe_id(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise WorkloadContractError(f"{label} is invalid")
    return value


def _json_object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise WorkloadContractError(f"{label} must be a string-keyed object")
    output = _detached_json(dict(value), label=label)
    if not isinstance(output, dict):
        raise WorkloadContractError(f"{label} must be an object")
    return output


_PUBLIC_PROBLEM_KEYS = frozenset(
    {
        "schema_version",
        "n",
        "ncols",
        "nnz",
        "storage_proxy_bytes",
        "row_nnz",
        "trusted_symmetry",
        "diagonal",
        "operator_norms",
    }
)
_ROW_NNZ_KEYS = frozenset({"min", "q25", "median", "q75", "max", "mean"})
_SYMMETRY_KEYS = frozenset(
    {"relative_error", "structurally_symmetric", "legal_class", "spd_certified"}
)
_DIAGONAL_KEYS = frozenset(
    {
        "zero_count",
        "min_nonzero_abs",
        "max_abs",
        "dynamic_range",
        "dynamic_range_saturated",
    }
)
_OPERATOR_NORM_KEYS = frozenset({"frobenius_norm", "infinity_norm"})
_LEGAL_CLASSES = frozenset(
    {
        "assembled_spd",
        "assembled_symmetric_indefinite",
        "assembled_nonsymmetric",
        "assembled_unknown",
    }
)


def validate_public_problem_card(value: Any) -> dict[str, Any]:
    """Validate the exact anonymous matrix-statistics allowlist.

    Identity, source names, paths, tags, hashes, raw entries, and solver hints
    have no extension point in this schema.  A future extension must use a new
    schema version.
    """

    card = _exact_object(value, keys=_PUBLIC_PROBLEM_KEYS, label="public_problem")
    if card["schema_version"] != PUBLIC_PROBLEM_SCHEMA:
        raise WorkloadContractError("public_problem schema version is unsupported")
    n = _positive_int(card["n"], label="public_problem.n")
    ncols = _positive_int(card["ncols"], label="public_problem.ncols")
    nnz = _nonnegative_int(card["nnz"], label="public_problem.nnz")
    storage = _nonnegative_int(
        card["storage_proxy_bytes"], label="public_problem.storage_proxy_bytes"
    )
    if nnz > n * ncols:
        raise WorkloadContractError("public_problem.nnz exceeds matrix capacity")

    row = _exact_object(
        card["row_nnz"], keys=_ROW_NNZ_KEYS, label="public_problem.row_nnz"
    )
    row_min = _nonnegative_int(row["min"], label="public_problem.row_nnz.min")
    row_max = _nonnegative_int(row["max"], label="public_problem.row_nnz.max")
    quantiles = [
        float(row_min),
        _finite_nonnegative(row["q25"], label="public_problem.row_nnz.q25"),
        _finite_nonnegative(
            row["median"], label="public_problem.row_nnz.median"
        ),
        _finite_nonnegative(row["q75"], label="public_problem.row_nnz.q75"),
        float(row_max),
    ]
    if quantiles != sorted(quantiles) or row_max > ncols:
        raise WorkloadContractError("public_problem row_nnz statistics are inconsistent")
    row_mean = _finite_nonnegative(
        row["mean"], label="public_problem.row_nnz.mean"
    )
    expected_mean = nnz / n
    if not math.isclose(row_mean, expected_mean, rel_tol=1e-12, abs_tol=1e-12):
        raise WorkloadContractError("public_problem row_nnz.mean disagrees with n and nnz")
    if row_mean < row_min or row_mean > row_max:
        raise WorkloadContractError("public_problem row_nnz.mean is outside its range")

    symmetry = _exact_object(
        card["trusted_symmetry"],
        keys=_SYMMETRY_KEYS,
        label="public_problem.trusted_symmetry",
    )
    _finite_nonnegative(
        symmetry["relative_error"],
        label="public_problem.trusted_symmetry.relative_error",
    )
    if type(symmetry["structurally_symmetric"]) is not bool:
        raise WorkloadContractError("structurally_symmetric must be boolean")
    if symmetry["legal_class"] not in _LEGAL_CLASSES:
        raise WorkloadContractError("public_problem legal_class is unsupported")
    if type(symmetry["spd_certified"]) is not bool:
        raise WorkloadContractError("spd_certified must be boolean")
    if symmetry["spd_certified"] and (
        n != ncols
        or not symmetry["structurally_symmetric"]
        or symmetry["legal_class"] != "assembled_spd"
    ):
        raise WorkloadContractError("public_problem SPD certificate is inconsistent")
    if symmetry["legal_class"] == "assembled_spd" and not symmetry["spd_certified"]:
        raise WorkloadContractError("assembled_spd requires a trusted SPD certificate")

    diagonal = _exact_object(
        card["diagonal"], keys=_DIAGONAL_KEYS, label="public_problem.diagonal"
    )
    diagonal_length = min(n, ncols)
    zero_count = _nonnegative_int(
        diagonal["zero_count"], label="public_problem.diagonal.zero_count"
    )
    if zero_count > diagonal_length:
        raise WorkloadContractError("diagonal.zero_count exceeds diagonal length")
    min_abs = diagonal["min_nonzero_abs"]
    dynamic_range = diagonal["dynamic_range"]
    if min_abs is not None:
        min_abs = _finite_nonnegative(
            min_abs, label="public_problem.diagonal.min_nonzero_abs"
        )
        if min_abs <= 0.0:
            raise WorkloadContractError("min_nonzero_abs must be positive or null")
    max_abs = _finite_nonnegative(
        diagonal["max_abs"], label="public_problem.diagonal.max_abs"
    )
    if dynamic_range is not None:
        dynamic_range = _finite_nonnegative(
            dynamic_range, label="public_problem.diagonal.dynamic_range"
        )
        if dynamic_range < 1.0:
            raise WorkloadContractError("diagonal.dynamic_range must be at least one")
    if type(diagonal["dynamic_range_saturated"]) is not bool:
        raise WorkloadContractError("dynamic_range_saturated must be boolean")
    if zero_count == diagonal_length:
        if min_abs is not None or max_abs != 0.0 or dynamic_range is not None:
            raise WorkloadContractError("all-zero diagonal statistics are inconsistent")
    elif min_abs is None or max_abs < min_abs or dynamic_range is None:
        raise WorkloadContractError("nonzero diagonal statistics are incomplete")
    elif not diagonal["dynamic_range_saturated"] and not math.isclose(
        dynamic_range, max_abs / min_abs, rel_tol=1e-12, abs_tol=0.0
    ):
        raise WorkloadContractError("diagonal.dynamic_range disagrees with min/max")

    norms = _exact_object(
        card["operator_norms"],
        keys=_OPERATOR_NORM_KEYS,
        label="public_problem.operator_norms",
    )
    frobenius = _finite_nonnegative(
        norms["frobenius_norm"], label="public_problem.operator_norms.frobenius_norm"
    )
    infinity = _finite_nonnegative(
        norms["infinity_norm"], label="public_problem.operator_norms.infinity_norm"
    )
    if frobenius < max_abs or infinity < max_abs:
        raise WorkloadContractError("operator norms are below diagonal.max_abs")

    return _detached_json(
        {
            **card,
            "n": n,
            "ncols": ncols,
            "nnz": nnz,
            "storage_proxy_bytes": storage,
        },
        label="public_problem",
    )


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


@dataclass(frozen=True)
class CoverageRule:
    """Frozen weighted coverage requirement over the RHS manifest."""

    weights: tuple[float, ...]
    threshold: float = 1.0

    def __post_init__(self) -> None:
        if not self.weights:
            raise WorkloadContractError("coverage weights must be nonempty")
        normalized = tuple(
            _finite_nonnegative(value, label="coverage weight")
            for value in self.weights
        )
        if sum(normalized) <= 0.0:
            raise WorkloadContractError("coverage weights must have positive total")
        threshold = float(self.threshold)
        if not math.isfinite(threshold) or threshold <= 0.0 or threshold > 1.0:
            raise WorkloadContractError("coverage threshold must be in (0, 1]")
        object.__setattr__(self, "weights", normalized)
        object.__setattr__(self, "threshold", threshold)

    @classmethod
    def all_required(cls, rhs_count: int) -> "CoverageRule":
        return cls(tuple(1.0 for _ in range(_positive_int(rhs_count, label="rhs_count"))))

    def metadata(self) -> dict[str, Any]:
        return {"weights": list(self.weights), "threshold": self.threshold}


@dataclass(frozen=True)
class WorkloadBudget:
    """Trusted limits; none of these values are model-controlled."""

    proposal_limit: int
    action_limit: int
    rhs_attempt_limit: int
    setup_build_limit: int
    native_call_limit: int
    rss_limit_bytes: int | None = None
    rss_scope: str = "native_process_tree"
    action_timeout_sec: float | None = None
    workload_timeout_sec: float | None = None
    deadline_scope: str = "numerical_worker"

    def __post_init__(self) -> None:
        for name in (
            "proposal_limit",
            "action_limit",
            "rhs_attempt_limit",
            "setup_build_limit",
            "native_call_limit",
        ):
            object.__setattr__(
                self, name, _positive_int(getattr(self, name), label=name)
            )
        if self.rss_limit_bytes is not None:
            object.__setattr__(
                self,
                "rss_limit_bytes",
                _positive_int(
                    self.rss_limit_bytes, label="rss_limit_bytes"
                ),
            )
        if self.rss_scope not in {"native_process_tree", "trusted_workload_tree"}:
            raise WorkloadContractError(
                "rss_scope must be 'native_process_tree' or 'trusted_workload_tree'"
            )
        object.__setattr__(
            self,
            "action_timeout_sec",
            _positive_float_or_none(
                self.action_timeout_sec, label="action_timeout_sec"
            ),
        )
        object.__setattr__(
            self,
            "workload_timeout_sec",
            _positive_float_or_none(
                self.workload_timeout_sec, label="workload_timeout_sec"
            ),
        )
        if self.deadline_scope not in {
            "numerical_worker",
            "end_to_end",
            "no_time_budget",
        }:
            raise WorkloadContractError(
                "deadline_scope must be 'numerical_worker', 'end_to_end', "
                "or 'no_time_budget'"
            )
        if self.deadline_scope == "no_time_budget" and (
            self.action_timeout_sec is not None
            or self.workload_timeout_sec is not None
        ):
            raise WorkloadContractError(
                "no_time_budget requires null action and workload timeouts"
            )

    def metadata(self) -> dict[str, Any]:
        return {
            "proposal_limit": self.proposal_limit,
            "action_limit": self.action_limit,
            "rhs_attempt_limit": self.rhs_attempt_limit,
            "setup_build_limit": self.setup_build_limit,
            "native_call_limit": self.native_call_limit,
            "rss_limit_bytes": self.rss_limit_bytes,
            "rss_scope": self.rss_scope,
            "action_timeout_sec": self.action_timeout_sec,
            "workload_timeout_sec": self.workload_timeout_sec,
            "deadline_scope": self.deadline_scope,
        }


@dataclass(frozen=True)
class WorkloadDescriptor:
    """Private immutable descriptor; numerical arrays live behind its digests."""

    workload_id: str
    operator_sha256: str
    rhs_sha256: tuple[str, ...]
    execution_contract_sha256: str
    arrival_mode: str
    initially_available_rhs: int
    expose_total_rhs: bool
    policy_mode: str
    coverage: CoverageRule
    budget: WorkloadBudget
    target_rtol: float
    target_atol: float
    public_problem: Mapping[str, Any]
    rhs_l2_norms: tuple[float, ...]
    rhs_adjacent_cosine_similarities: tuple[float | None, ...]
    rhs_adjacent_normalized_l2_differences: tuple[float | None, ...]
    coordinate_system_sha256: str | None = None
    trusted_symmetry_gate: float = 1.0e-10
    rhs_near_zero_threshold: float = 1.0e-30
    schema_version: str = WORKLOAD_DESCRIPTOR_SCHEMA
    _public_problem_json: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.schema_version != WORKLOAD_DESCRIPTOR_SCHEMA:
            raise WorkloadContractError("workload descriptor schema is unsupported")
        object.__setattr__(self, "workload_id", _safe_id(self.workload_id, label="workload_id"))
        object.__setattr__(
            self,
            "operator_sha256",
            _require_hash(self.operator_sha256, label="operator_sha256"),
        )
        rhs_hashes = tuple(
            _require_hash(value, label="rhs_sha256 entry") for value in self.rhs_sha256
        )
        if not rhs_hashes:
            raise WorkloadContractError("rhs_sha256 must be nonempty")
        object.__setattr__(self, "rhs_sha256", rhs_hashes)
        object.__setattr__(
            self,
            "execution_contract_sha256",
            _require_hash(
                self.execution_contract_sha256,
                label="execution_contract_sha256",
            ),
        )
        coordinate = self.coordinate_system_sha256 or self.operator_sha256
        object.__setattr__(
            self,
            "coordinate_system_sha256",
            _require_hash(coordinate, label="coordinate_system_sha256"),
        )
        if self.arrival_mode not in {"batch", "stream"}:
            raise WorkloadContractError("arrival_mode must be 'batch' or 'stream'")
        available = _nonnegative_int(
            self.initially_available_rhs, label="initially_available_rhs"
        )
        if available > len(rhs_hashes):
            raise WorkloadContractError("initially_available_rhs exceeds rhs_count")
        if self.arrival_mode == "batch" and available != len(rhs_hashes):
            raise WorkloadContractError("batch workloads must expose every RHS initially")
        object.__setattr__(self, "initially_available_rhs", available)
        if type(self.expose_total_rhs) is not bool:
            raise WorkloadContractError("expose_total_rhs must be boolean")
        if self.policy_mode not in {"one_shot", "agentic"}:
            raise WorkloadContractError("policy_mode must be 'one_shot' or 'agentic'")
        if self.policy_mode == "one_shot" and self.budget.proposal_limit != 1:
            raise WorkloadContractError("one_shot requires proposal_limit=1")
        if len(self.coverage.weights) != len(rhs_hashes):
            raise WorkloadContractError("coverage weights must match rhs_count")
        rtol = _finite_nonnegative(self.target_rtol, label="target_rtol")
        atol = _finite_nonnegative(self.target_atol, label="target_atol")
        if rtol == 0.0 and atol == 0.0:
            raise WorkloadContractError("target_rtol and target_atol cannot both be zero")
        object.__setattr__(self, "target_rtol", rtol)
        object.__setattr__(self, "target_atol", atol)
        public_problem = validate_public_problem_card(self.public_problem)
        object.__setattr__(self, "public_problem", public_problem)
        object.__setattr__(
            self, "_public_problem_json", canonical_json(public_problem)
        )
        symmetry_gate = _finite_nonnegative(
            self.trusted_symmetry_gate, label="trusted_symmetry_gate"
        )
        object.__setattr__(self, "trusted_symmetry_gate", symmetry_gate)
        rhs_norms = tuple(
            _finite_nonnegative(value, label="rhs_l2_norms entry")
            for value in self.rhs_l2_norms
        )
        if len(rhs_norms) != len(rhs_hashes):
            raise WorkloadContractError("rhs_l2_norms must match rhs_count")
        object.__setattr__(self, "rhs_l2_norms", rhs_norms)
        threshold = _finite_nonnegative(
            self.rhs_near_zero_threshold, label="rhs_near_zero_threshold"
        )
        if threshold <= 0.0:
            raise WorkloadContractError("rhs_near_zero_threshold must be positive")
        object.__setattr__(self, "rhs_near_zero_threshold", threshold)
        for norm in rhs_norms:
            target_residual = max(atol, rtol * max(norm, threshold))
            if not math.isfinite(target_residual) or target_residual <= 0.0:
                raise WorkloadContractError(
                    "RHS scale and tolerances do not define a finite positive target"
                )
        cosines = tuple(self.rhs_adjacent_cosine_similarities)
        differences = tuple(self.rhs_adjacent_normalized_l2_differences)
        expected_pairs = max(len(rhs_hashes) - 1, 0)
        if len(cosines) != expected_pairs or len(differences) != expected_pairs:
            raise WorkloadContractError(
                "adjacent RHS summaries must contain rhs_count-1 entries"
            )
        normalized_cosines: list[float | None] = []
        normalized_differences: list[float | None] = []
        for index, (cosine, difference) in enumerate(
            zip(cosines, differences, strict=True)
        ):
            left = rhs_norms[index]
            right = rhs_norms[index + 1]
            undefined = left <= threshold or right <= threshold
            if undefined:
                if cosine is not None or difference is not None:
                    raise WorkloadContractError(
                        "zero/near-zero adjacent RHS pairs require null similarity values"
                    )
                normalized_cosines.append(None)
                normalized_differences.append(None)
                continue
            if cosine is None or difference is None:
                raise WorkloadContractError(
                    "nonzero adjacent RHS pairs require both similarity values"
                )
            cosine_value = float(cosine)
            difference_value = float(difference)
            if (
                isinstance(cosine, bool)
                or not isinstance(cosine, (int, float))
                or not math.isfinite(cosine_value)
                or cosine_value < -1.0
                or cosine_value > 1.0
            ):
                raise WorkloadContractError("adjacent RHS cosine must be in [-1, 1]")
            if (
                isinstance(difference, bool)
                or not isinstance(difference, (int, float))
                or not math.isfinite(difference_value)
                or difference_value < 0.0
                or difference_value > 2.0
            ):
                raise WorkloadContractError(
                    "adjacent normalized L2 difference must be in [0, 2]"
                )
            pair_scale = max(left, right)
            scaled_left = left / pair_scale
            scaled_right = right / pair_scale
            expected_squared = (
                scaled_left * scaled_left
                + scaled_right * scaled_right
                - 2.0 * scaled_left * scaled_right * cosine_value
            )
            expected_difference = math.sqrt(max(expected_squared, 0.0))
            if not math.isclose(
                difference_value,
                expected_difference,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise WorkloadContractError(
                    "adjacent normalized L2 difference disagrees with norms and cosine"
                )
            normalized_cosines.append(cosine_value)
            normalized_differences.append(difference_value)
        object.__setattr__(
            self, "rhs_adjacent_cosine_similarities", tuple(normalized_cosines)
        )
        object.__setattr__(
            self,
            "rhs_adjacent_normalized_l2_differences",
            tuple(normalized_differences),
        )

    @property
    def rhs_count(self) -> int:
        return len(self.rhs_sha256)

    @property
    def regime(self) -> str:
        return "single_rhs" if self.rhs_count == 1 else "same_matrix_multi_rhs"

    def private_metadata(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workload_id": self.workload_id,
            "operator_sha256": self.operator_sha256,
            "rhs_sha256": list(self.rhs_sha256),
            "coordinate_system_sha256": self.coordinate_system_sha256,
            "execution_contract_sha256": self.execution_contract_sha256,
            "arrival_mode": self.arrival_mode,
            "initially_available_rhs": self.initially_available_rhs,
            "expose_total_rhs": self.expose_total_rhs,
            "policy_mode": self.policy_mode,
            "coverage": self.coverage.metadata(),
            "budget": self.budget.metadata(),
            "target": {"rtol": self.target_rtol, "atol": self.target_atol},
            "public_problem": json.loads(self._public_problem_json),
            "trusted_symmetry_gate": self.trusted_symmetry_gate,
            "rhs_l2_norms": list(self.rhs_l2_norms),
            "rhs_adjacent_cosine_similarities": list(
                self.rhs_adjacent_cosine_similarities
            ),
            "rhs_adjacent_normalized_l2_differences": list(
                self.rhs_adjacent_normalized_l2_differences
            ),
            "rhs_near_zero_threshold": self.rhs_near_zero_threshold,
        }

    @property
    def descriptor_sha256(self) -> str:
        return canonical_sha256(self.private_metadata())

    def public_rhs_summary(self, visible_rhs_count: int) -> dict[str, Any]:
        """Summarize only the arrived prefix; never inspect future RHS norms."""

        visible = _nonnegative_int(visible_rhs_count, label="visible_rhs_count")
        if visible > self.rhs_count:
            raise WorkloadContractError("visible_rhs_count exceeds rhs_count")
        norms = self.rhs_l2_norms[:visible]
        norm_distribution = (
            {
                "min": None,
                "q25": None,
                "median": None,
                "q75": None,
                "max": None,
                "mean": None,
            }
            if not norms
            else {
                "min": min(norms),
                "q25": _quantile(norms, 0.25),
                "median": _quantile(norms, 0.5),
                "q75": _quantile(norms, 0.75),
                "max": max(norms),
                "mean": sum(norms) / len(norms),
            }
        )
        threshold = self.rhs_near_zero_threshold
        visible_pair_count = max(visible - 1, 0)
        cosines = self.rhs_adjacent_cosine_similarities[:visible_pair_count]
        differences = self.rhs_adjacent_normalized_l2_differences[
            :visible_pair_count
        ]

        def metric_distribution(
            values: Sequence[float | None],
        ) -> dict[str, float | None]:
            defined = [float(value) for value in values if value is not None]
            if not defined:
                return {
                    "min": None,
                    "q25": None,
                    "median": None,
                    "q75": None,
                    "max": None,
                    "mean": None,
                }
            return {
                "min": min(defined),
                "q25": _quantile(defined, 0.25),
                "median": _quantile(defined, 0.5),
                "q75": _quantile(defined, 0.75),
                "max": max(defined),
                "mean": sum(defined) / len(defined),
            }

        return {
            "schema_version": "autopcg-visible-rhs-summary-v1",
            "visible_rhs_count": visible,
            "l2_norm": norm_distribution,
            "zero_count": sum(value == 0.0 for value in norms),
            "near_zero_nonzero_count": sum(
                0.0 < value <= threshold for value in norms
            ),
            "near_zero_threshold": threshold,
            "pairwise_similarity": {
                "status": "preregistered_adjacent_prefix",
                "visible_adjacent_pair_count": visible_pair_count,
                "undefined_near_zero_pair_count": sum(
                    value is None for value in cosines
                ),
                "cosine_similarity": metric_distribution(cosines),
                "normalized_l2_difference": metric_distribution(differences),
                "normalized_l2_difference_definition": (
                    "||b_i-b_(i-1)||2/max(||b_i||2,||b_(i-1)||2)"
                ),
            },
        }

    def public_problem_metadata(self) -> dict[str, Any]:
        return json.loads(self._public_problem_json)


@dataclass(frozen=True)
class CanonicalAction:
    """Strict, backend-neutral action submitted by a policy."""

    kind: str
    rhs_selector: str | None = None
    decision_mode: str | None = None
    decision_rhs_count: int | None = None
    backend: str | None = None
    configuration: Mapping[str, Any] | None = None
    setup_operation: str | None = None
    rhs_per_setup: int | None = None
    native_rhs_block_size: int | None = None
    initial_guess: str | None = None
    schema_version: str = WORKLOAD_ACTION_SCHEMA

    def metadata(self) -> dict[str, Any]:
        if self.kind == "stop":
            return {"schema_version": self.schema_version, "kind": "stop"}
        return {
            "schema_version": self.schema_version,
            "kind": "execute",
            "rhs_selector": self.rhs_selector,
            "decision_scope": (
                {"mode": "count", "rhs_count": self.decision_rhs_count}
                if self.decision_mode == "count"
                else {"mode": "until_eos"}
            ),
            "solver": {
                "backend": self.backend,
                "configuration": dict(self.configuration or {}),
            },
            "lifecycle": {
                "setup_operation": self.setup_operation,
                "rhs_per_setup": self.rhs_per_setup,
                "native_rhs_block_size": self.native_rhs_block_size,
                "initial_guess": self.initial_guess,
            },
        }

    @property
    def action_sha256(self) -> str:
        return canonical_sha256(self.metadata())


def parse_action(value: Any) -> CanonicalAction:
    """Parse one exact response without aliases, defaults, or silent repair."""

    if not isinstance(value, Mapping):
        raise WorkloadContractError("action must be an object")
    raw = dict(value)
    if raw.get("schema_version") != WORKLOAD_ACTION_SCHEMA:
        raise WorkloadContractError("action schema version is unsupported")
    kind = raw.get("kind")
    if kind == "stop":
        if set(raw) != _STOP_KEYS:
            raise WorkloadContractError("stop action has an unexpected schema")
        return CanonicalAction(kind="stop")
    if kind != "execute" or set(raw) != _EXECUTE_KEYS:
        raise WorkloadContractError("execute action has an unexpected schema")
    selector = raw.get("rhs_selector")
    if selector not in RHS_SELECTORS:
        raise WorkloadContractError("rhs_selector is unsupported")
    decision_scope = raw.get("decision_scope")
    if not isinstance(decision_scope, Mapping):
        raise WorkloadContractError("decision_scope must be an object")
    decision_scope = dict(decision_scope)
    decision_mode = decision_scope.get("mode")
    if decision_mode == "count":
        if set(decision_scope) != _COUNT_SCOPE_KEYS:
            raise WorkloadContractError("count decision_scope has an unexpected schema")
        decision_count: int | None = _positive_int(
            decision_scope.get("rhs_count"), label="decision_scope.rhs_count"
        )
    elif decision_mode == "until_eos":
        if set(decision_scope) != _UNTIL_EOS_SCOPE_KEYS:
            raise WorkloadContractError(
                "until_eos decision_scope has an unexpected schema"
            )
        decision_count = None
    else:
        raise WorkloadContractError("decision_scope.mode is unsupported")
    solver = raw.get("solver")
    if not isinstance(solver, Mapping) or set(solver) != _SOLVER_KEYS:
        raise WorkloadContractError("solver has an unexpected schema")
    backend = _safe_id(solver.get("backend"), label="solver.backend")
    configuration = _json_object(
        solver.get("configuration"), label="solver.configuration"
    )
    lifecycle = raw.get("lifecycle")
    if not isinstance(lifecycle, Mapping) or set(lifecycle) != _LIFECYCLE_KEYS:
        raise WorkloadContractError("lifecycle has an unexpected schema")
    setup_operation = lifecycle.get("setup_operation")
    if setup_operation not in SETUP_OPERATIONS:
        raise WorkloadContractError("setup_operation is unsupported")
    rhs_per_setup = _positive_int(
        lifecycle.get("rhs_per_setup"), label="rhs_per_setup"
    )
    native_block = _positive_int(
        lifecycle.get("native_rhs_block_size"), label="native_rhs_block_size"
    )
    initial_guess = lifecycle.get("initial_guess")
    if not isinstance(initial_guess, str) or not initial_guess:
        raise WorkloadContractError("initial_guess must be a nonempty string")
    if native_block > rhs_per_setup:
        raise WorkloadContractError(
            "native_rhs_block_size cannot exceed rhs_per_setup"
        )
    if decision_count is not None and native_block > decision_count:
        raise WorkloadContractError(
            "native_rhs_block_size cannot exceed decision_scope.rhs_count"
        )
    return CanonicalAction(
        kind="execute",
        rhs_selector=selector,
        decision_mode=str(decision_mode),
        decision_rhs_count=decision_count,
        backend=backend,
        configuration=configuration,
        setup_operation=setup_operation,
        rhs_per_setup=rhs_per_setup,
        native_rhs_block_size=native_block,
        initial_guess=initial_guess,
    )


def parse_action_json(source: str) -> CanonicalAction:
    """Decode JSON while rejecting duplicate object keys at every depth."""

    if type(source) is not str:
        raise WorkloadContractError("action JSON must be a string")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise WorkloadContractError(
                    f"action JSON contains duplicate key {key!r}"
                )
            output[key] = value
        return output

    def reject_constant(value: str) -> Any:
        raise WorkloadContractError(
            f"action JSON contains non-finite constant {value!r}"
        )

    try:
        decoded = json.loads(
            source,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except WorkloadContractError:
        raise
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise WorkloadContractError("action JSON is invalid") from exc
    return parse_action(decoded)


def project_public_card(
    descriptor: WorkloadDescriptor,
    *,
    state: Mapping[str, Any],
    capabilities: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project a path-, identity-, and fingerprint-free card for the proposer."""

    public_state = _json_object(state, label="public state")
    capability_rows = [
        _json_object(row, label="backend capability") for row in capabilities
    ]
    end_of_stream = public_state.get("end_of_stream") is True
    rhs_total: int | None = descriptor.rhs_count if descriptor.expose_total_rhs else None
    # A hidden-total stream must not disclose whether the private horizon is
    # K=1 or K>1 through a derived label.  Once EOS has actually been observed,
    # the true regime is no longer secret and may be reported normally.
    public_regime = (
        descriptor.regime
        if descriptor.expose_total_rhs or end_of_stream
        else "ordered_rhs_stream"
    )
    return {
        "schema_version": WORKLOAD_CARD_SCHEMA,
        "regime": public_regime,
        "arrival": {
            "mode": descriptor.arrival_mode,
            "rhs_total": rhs_total,
            "total_known": descriptor.expose_total_rhs,
            "available_rhs": public_state.get("available_rhs"),
            "end_of_stream": public_state.get("end_of_stream"),
        },
        "requirements": {
            "target_rtol": descriptor.target_rtol,
            "target_atol": descriptor.target_atol,
            "acceptance_norm": "original_system_relative_l2",
            "coverage_threshold": descriptor.coverage.threshold,
            "coverage_weights_public": "equal"
            if len(set(descriptor.coverage.weights)) == 1
            else "nonuniform_private",
        },
        "policy_mode": descriptor.policy_mode,
        "problem": {
            **descriptor.public_problem_metadata(),
            "rhs_summary": public_state.get("rhs_summary"),
        },
        "resources": {
            "memory_limit_bytes": descriptor.budget.rss_limit_bytes,
            "memory_scope": descriptor.budget.rss_scope,
            "required_memory_metric_kind": (
                None
                if descriptor.budget.rss_limit_bytes is None
                else "cgroup_v2_memory_peak_charge"
            ),
            "action_timeout_sec": descriptor.budget.action_timeout_sec,
            "workload_timeout_sec": descriptor.budget.workload_timeout_sec,
            "deadline_scope": descriptor.budget.deadline_scope,
        },
        "remaining_budget": public_state.get("remaining_budget"),
        "lifecycle_state": {
            "accepted_rhs": public_state.get("accepted_rhs"),
            "failed_rhs": public_state.get("failed_rhs"),
            "pending_rhs": public_state.get("pending_rhs"),
            "coverage": public_state.get("coverage"),
            "previous_verified_available": public_state.get(
                "previous_verified_available"
            ),
            "previous_verified_backend": public_state.get(
                "previous_verified_backend"
            ),
            "active_setup": public_state.get("active_setup"),
            "next_rhs_context": public_state.get("next_rhs_context"),
            "phase": public_state.get("phase"),
        },
        "verified_feedback": public_state.get("feedback"),
        "backends": capability_rows,
    }

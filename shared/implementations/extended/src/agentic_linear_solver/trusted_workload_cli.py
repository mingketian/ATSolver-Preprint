"""Thin file-driven entry point for the Trusted Workload Worker.

This module does not implement solver policy.  It turns one trusted run
specification into the hash-bound bootstrap consumed by
``ManagedWorkloadWorker`` and replays an explicit sequence of agent actions and
trusted stream-arrival events.  An online agent may use the same preparation
function and call the worker methods directly after inspecting each public
card/event.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence

from .hypredrive_backend import load_matrix
from .trusted_workload_worker import (
    TRUSTED_WORKER_BOOTSTRAP_SCHEMA,
    ManagedWorkloadWorker,
    TrustedWorkloadWorkerError,
)
from .workload_contract import (
    CoverageRule,
    WorkloadBudget,
    canonical_json,
    canonical_sha256,
    parse_action,
)
from .workload_inputs import (
    WORKLOAD_INPUT_BUILDER_SCHEMA,
    build_bound_workload,
    load_rhs_values,
)


TRUSTED_WORKLOAD_RUN_SPEC_SCHEMA = "autopcg-trusted-workload-run-spec-v1"
TRUSTED_WORKLOAD_RUN_RESULT_SCHEMA = "autopcg-trusted-workload-run-result-v1"
TRUSTED_WORKLOAD_RUN_AUDIT_SCHEMA = "autopcg-trusted-workload-run-audit-v1"
TRUSTED_WORKLOAD_RUN_FAILURE_SCHEMA = "autopcg-trusted-workload-run-failure-v1"

_RUN_KEYS = frozenset({"schema_version", "workload", "backends", "steps"})
_WORKLOAD_KEYS = frozenset(
    {
        "workload_id",
        "matrix_path",
        "rhs_path",
        "structure_authority",
        "trusted_legal_class",
        "trusted_spd_certified",
        "symmetry_gate",
        "rhs_near_zero_threshold",
        "arrival",
        "policy_mode",
        "coverage",
        "budget",
        "target",
        "execution_contract",
    }
)
_ARRIVAL_KEYS = frozenset(
    {"mode", "initially_available_rhs", "expose_total_rhs"}
)
_BUDGET_KEYS = frozenset(
    {
        "proposal_limit",
        "action_limit",
        "rhs_attempt_limit",
        "setup_build_limit",
        "native_call_limit",
        "memory_limit_bytes",
        "action_timeout_sec",
        "workload_timeout_sec",
        "deadline_scope",
    }
)
_TARGET_KEYS = frozenset({"rtol", "atol"})
_ALL_COVERAGE_KEYS = frozenset({"mode"})
_WEIGHTED_COVERAGE_KEYS = frozenset({"mode", "weights", "threshold"})
_HYPRE_KEYS = frozenset({"kind", "executable", "build_receipt"})
_SUPERLU_KEYS = frozenset(
    {"kind", "executable", "build_receipt", "temporary_root"}
)
_AGENT_STEP_KEYS = frozenset({"kind", "action"})
_RELEASE_STEP_KEYS = frozenset({"kind", "count"})
_EOS_STEP_KEYS = frozenset({"kind"})


class TrustedWorkloadRunError(ValueError):
    """A run specification or file-driven execution is invalid."""


def _exact_object(
    value: Any, *, keys: frozenset[str] | None, label: str
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise TrustedWorkloadRunError(f"{label} must be a string-keyed object")
    output = dict(value)
    if keys is not None and set(output) != keys:
        missing = sorted(keys - set(output))
        unknown = sorted(set(output) - keys)
        raise TrustedWorkloadRunError(
            f"{label} has missing keys {missing!r} and unknown keys {unknown!r}"
        )
    return output


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TrustedWorkloadRunError(f"{label} must be a positive integer")
    return int(value)


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TrustedWorkloadRunError(f"{label} must be a nonnegative integer")
    return int(value)


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrustedWorkloadRunError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise TrustedWorkloadRunError(f"{label} must be finite and nonnegative")
    return result


def _positive_float_or_none(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    result = _finite_nonnegative(value, label=label)
    if result <= 0.0:
        raise TrustedWorkloadRunError(f"{label} must be positive or null")
    return result


def _load_json_document(path: Path) -> tuple[dict[str, Any], str]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise TrustedWorkloadRunError(
                    f"run specification contains duplicate key {key!r}"
                )
            output[key] = value
        return output

    def reject_constant(value: str) -> Any:
        raise TrustedWorkloadRunError(
            f"run specification contains non-finite constant {value!r}"
        )

    try:
        encoded = path.read_bytes()
        text = encoded.decode("utf-8")
        decoded = json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except TrustedWorkloadRunError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrustedWorkloadRunError("run specification cannot be decoded") from exc
    raw = _exact_object(decoded, keys=_RUN_KEYS, label="run specification")
    return raw, hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return _load_json_document(path)[0]


def _resolved_path(
    value: Any, *, base: Path, label: str, nullable: bool = False
) -> Path | None:
    if value is None and nullable:
        return None
    if type(value) is not str or not value:
        raise TrustedWorkloadRunError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path.resolve(strict=False)


def _coverage(value: Any, *, rhs_count: int) -> CoverageRule:
    raw = _exact_object(value, keys=None, label="coverage")
    mode = raw.get("mode")
    if mode == "all_required":
        _exact_object(raw, keys=_ALL_COVERAGE_KEYS, label="coverage")
        return CoverageRule.all_required(rhs_count)
    if mode != "weighted":
        raise TrustedWorkloadRunError("coverage.mode is unsupported")
    raw = _exact_object(raw, keys=_WEIGHTED_COVERAGE_KEYS, label="coverage")
    weights = raw["weights"]
    if type(weights) is not list:
        raise TrustedWorkloadRunError("coverage.weights must be an array")
    try:
        return CoverageRule(tuple(weights), raw["threshold"])
    except (TypeError, ValueError) as exc:
        raise TrustedWorkloadRunError("coverage is invalid") from exc


def _budget(value: Any) -> WorkloadBudget:
    raw = _exact_object(value, keys=_BUDGET_KEYS, label="budget")
    memory_limit = _positive_int(
        raw["memory_limit_bytes"], label="budget.memory_limit_bytes"
    )
    workload_timeout = _positive_float_or_none(
        raw["workload_timeout_sec"], label="budget.workload_timeout_sec"
    )
    if workload_timeout is None:
        raise TrustedWorkloadRunError(
            "budget.workload_timeout_sec must be explicitly positive"
        )
    try:
        return WorkloadBudget(
            proposal_limit=_positive_int(
                raw["proposal_limit"], label="budget.proposal_limit"
            ),
            action_limit=_positive_int(
                raw["action_limit"], label="budget.action_limit"
            ),
            rhs_attempt_limit=_positive_int(
                raw["rhs_attempt_limit"], label="budget.rhs_attempt_limit"
            ),
            setup_build_limit=_positive_int(
                raw["setup_build_limit"], label="budget.setup_build_limit"
            ),
            native_call_limit=_positive_int(
                raw["native_call_limit"], label="budget.native_call_limit"
            ),
            rss_limit_bytes=memory_limit,
            rss_scope="trusted_workload_tree",
            action_timeout_sec=_positive_float_or_none(
                raw["action_timeout_sec"], label="budget.action_timeout_sec"
            ),
            workload_timeout_sec=workload_timeout,
            deadline_scope=raw["deadline_scope"],
        )
    except (TypeError, ValueError) as exc:
        raise TrustedWorkloadRunError("budget is invalid") from exc


def _backend_specs(value: Any, *, base: Path) -> list[dict[str, Any]]:
    if type(value) is not list or not value:
        raise TrustedWorkloadRunError("backends must be a nonempty array")
    output: list[dict[str, Any]] = []
    kinds: set[str] = set()
    for index, item in enumerate(value):
        raw = _exact_object(item, keys=None, label=f"backends[{index}]")
        kind = raw.get("kind")
        if type(kind) is not str or kind in kinds:
            raise TrustedWorkloadRunError("backend kinds must be unique strings")
        kinds.add(kind)
        if kind == "hypre_native_session":
            raw = _exact_object(
                raw, keys=_HYPRE_KEYS, label=f"backends[{index}]"
            )
            executable = _resolved_path(
                raw["executable"], base=base, label="HYPRE executable"
            )
            receipt = _resolved_path(
                raw["build_receipt"], base=base, label="HYPRE build receipt"
            )
            output.append(
                {
                    "kind": kind,
                    "executable_path": str(executable),
                    "build_receipt_path": str(receipt),
                }
            )
        elif kind in ("superlu_serial_session", "superlu_mt_session"):
            raw = _exact_object(
                raw, keys=_SUPERLU_KEYS, label=f"backends[{index}]"
            )
            executable = _resolved_path(
                raw["executable"], base=base, label="SuperLU executable"
            )
            receipt = _resolved_path(
                raw["build_receipt"], base=base, label="SuperLU build receipt"
            )
            temporary = _resolved_path(
                raw["temporary_root"],
                base=base,
                label="SuperLU temporary root",
                nullable=True,
            )
            output.append(
                {
                    "kind": kind,
                    "executable_path": str(executable),
                    "build_receipt_path": str(receipt),
                    "session_timeout_sec": None,
                    "temporary_root": None if temporary is None else str(temporary),
                }
            )
        else:
            raise TrustedWorkloadRunError(f"unsupported backend kind {kind!r}")
    return output


def _steps(value: Any) -> list[dict[str, Any]]:
    if type(value) is not list or not value:
        raise TrustedWorkloadRunError("steps must be a nonempty array")
    output: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        raw = _exact_object(item, keys=None, label=f"steps[{index}]")
        kind = raw.get("kind")
        if kind == "agent_action":
            raw = _exact_object(
                raw, keys=_AGENT_STEP_KEYS, label=f"steps[{index}]"
            )
            try:
                action = parse_action(raw["action"]).metadata()
            except (TypeError, ValueError) as exc:
                raise TrustedWorkloadRunError(
                    f"steps[{index}].action is invalid"
                ) from exc
            output.append({"kind": kind, "action": action})
        elif kind == "release_rhs":
            raw = _exact_object(
                raw, keys=_RELEASE_STEP_KEYS, label=f"steps[{index}]"
            )
            output.append(
                {
                    "kind": kind,
                    "count": _positive_int(
                        raw["count"], label=f"steps[{index}].count"
                    ),
                }
            )
        elif kind == "end_of_stream":
            _exact_object(raw, keys=_EOS_STEP_KEYS, label=f"steps[{index}]")
            output.append({"kind": kind})
        else:
            raise TrustedWorkloadRunError(f"steps[{index}].kind is unsupported")
    return output


def prepare_run_spec(
    value: Mapping[str, Any], *, source_directory: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a run specification and construct an exact worker bootstrap."""

    raw = _exact_object(value, keys=_RUN_KEYS, label="run specification")
    if raw["schema_version"] != TRUSTED_WORKLOAD_RUN_SPEC_SCHEMA:
        raise TrustedWorkloadRunError("run specification schema is unsupported")
    workload = _exact_object(raw["workload"], keys=_WORKLOAD_KEYS, label="workload")
    matrix_path = _resolved_path(
        workload["matrix_path"], base=source_directory, label="matrix path"
    )
    rhs_path = _resolved_path(
        workload["rhs_path"], base=source_directory, label="RHS path"
    )
    if matrix_path is None or rhs_path is None:
        raise TrustedWorkloadRunError("matrix and RHS paths must be present")
    matrix = load_matrix(matrix_path)
    rhs = load_rhs_values(rhs_path, n=matrix.shape[0])
    rhs_count = int(rhs.shape[1])

    authority = _exact_object(
        workload["structure_authority"], keys=None, label="structure_authority"
    )
    if not authority:
        raise TrustedWorkloadRunError("structure_authority must be nonempty")
    authority_sha256 = canonical_sha256(authority)
    arrival = _exact_object(
        workload["arrival"], keys=_ARRIVAL_KEYS, label="arrival"
    )
    initially_available = arrival["initially_available_rhs"]
    if initially_available == "all":
        initially_available = rhs_count
    else:
        initially_available = _nonnegative_int(
            initially_available, label="arrival.initially_available_rhs"
        )
    if type(arrival["expose_total_rhs"]) is not bool:
        raise TrustedWorkloadRunError("arrival.expose_total_rhs must be boolean")
    target = _exact_object(workload["target"], keys=_TARGET_KEYS, label="target")
    target_rtol = _finite_nonnegative(target["rtol"], label="target.rtol")
    target_atol = _finite_nonnegative(target["atol"], label="target.atol")
    symmetry_gate = _finite_nonnegative(
        workload["symmetry_gate"], label="symmetry_gate"
    )
    near_zero = _finite_nonnegative(
        workload["rhs_near_zero_threshold"],
        label="rhs_near_zero_threshold",
    )
    execution_payload = _exact_object(
        workload["execution_contract"], keys=None, label="execution_contract"
    )
    coverage = _coverage(workload["coverage"], rhs_count=rhs_count)
    budget = _budget(workload["budget"])
    try:
        bound = build_bound_workload(
            workload_id=workload["workload_id"],
            matrix=matrix,
            rhs_values=rhs,
            trusted_legal_class=workload["trusted_legal_class"],
            trusted_spd_certified=workload["trusted_spd_certified"],
            structure_authority_sha256=authority_sha256,
            arrival_mode=arrival["mode"],
            initially_available_rhs=initially_available,
            expose_total_rhs=arrival["expose_total_rhs"],
            policy_mode=workload["policy_mode"],
            coverage=coverage,
            budget=budget,
            target_rtol=target_rtol,
            target_atol=target_atol,
            coordinate_system_sha256=execution_payload.get(
                "coordinate_system_sha256"
            ),
            rhs_near_zero_threshold=near_zero,
            symmetry_gate=symmetry_gate,
            execution_contract=execution_payload,
        )
    except (TypeError, ValueError) as exc:
        raise TrustedWorkloadRunError("workload declaration is invalid") from exc

    execution_contract = {
        "schema_version": WORKLOAD_INPUT_BUILDER_SCHEMA,
        "structure_authority_sha256": authority_sha256,
        "trusted_legal_class": workload["trusted_legal_class"],
        "trusted_spd_certified": workload["trusted_spd_certified"],
        "symmetry_gate": symmetry_gate,
        "rhs_near_zero_threshold": near_zero,
        "contract": execution_payload,
        "coverage": coverage.metadata(),
        "budget": budget.metadata(),
        "target": {"rtol": target_rtol, "atol": target_atol},
    }
    if (
        canonical_sha256(execution_contract)
        != bound.descriptor.execution_contract_sha256
    ):
        raise TrustedWorkloadRunError("execution-contract construction drifted")
    bootstrap = {
        "schema_version": TRUSTED_WORKER_BOOTSTRAP_SCHEMA,
        "descriptor": bound.descriptor.private_metadata(),
        "execution_contract": execution_contract,
        "structure_authority": authority,
        "matrix_path": str(matrix_path),
        "rhs_path": str(rhs_path),
        "backends": _backend_specs(raw["backends"], base=source_directory),
    }
    # The worker performs a second exact validation after process isolation.
    canonical_json(bootstrap)
    return bootstrap, _steps(raw["steps"])


def _write_json_atomic(
    path: Path, value: Mapping[str, Any], *, overwrite: bool
) -> None:
    if not path.is_absolute():
        raise TrustedWorkloadRunError("output paths must be absolute")
    if path.exists() and not overwrite:
        raise TrustedWorkloadRunError(
            f"refusing to overwrite existing output without --overwrite: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(dict(value)) + "\n").encode("ascii")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _preflight_output_paths(
    *,
    output: Path,
    audit_output: Path,
    protected_inputs: Sequence[Path],
    overwrite: bool,
) -> None:
    resolved_output = output.resolve(strict=False)
    resolved_audit = audit_output.resolve(strict=False)
    if resolved_output == resolved_audit:
        raise TrustedWorkloadRunError("public and private output paths must differ")
    protected = {path.resolve(strict=False) for path in protected_inputs}
    if resolved_output in protected or resolved_audit in protected:
        raise TrustedWorkloadRunError("an output path aliases a protected input")
    if not overwrite:
        existing = [
            str(path)
            for path in (resolved_output, resolved_audit)
            if path.exists()
        ]
        if existing:
            raise TrustedWorkloadRunError(
                "refusing to overwrite existing output without --overwrite: "
                + ", ".join(existing)
            )


def execute_prepared_run(
    *,
    bootstrap: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    formal_resources: bool,
    cgroup_parent: Path | None,
    resource_launcher_path: Path | None,
    expected_resource_launcher_sha256: str | None,
    poll_interval_sec: float,
    startup_timeout_sec: float,
    worker_factory: Callable[..., ManagedWorkloadWorker] = ManagedWorkloadWorker,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a prepared replay and return public and private envelopes."""

    worker: ManagedWorkloadWorker | None = None
    try:
        worker = worker_factory(
            bootstrap,
            formal_resources=formal_resources,
            cgroup_parent=cgroup_parent,
            resource_launcher_path=resource_launcher_path,
            expected_resource_launcher_sha256=expected_resource_launcher_sha256,
            poll_interval_sec=poll_interval_sec,
            startup_timeout_sec=startup_timeout_sec,
        )
        initial_card = worker.public_initial_card
        events: list[dict[str, Any]] = []
        with worker:
            for step in steps:
                kind = step["kind"]
                if kind == "agent_action":
                    event = worker.submit_action(step["action"])
                elif kind == "release_rhs":
                    event = worker.release_rhs(int(step["count"]))
                elif kind == "end_of_stream":
                    event = worker.end_of_stream()
                else:  # prepare_run_spec makes this unreachable.
                    raise TrustedWorkloadRunError("prepared step kind is unsupported")
                events.append({"kind": kind, "event": event})
            result = worker.result()
            if result.get("phase") != "terminal":
                raise TrustedWorkloadRunError(
                    "the replay ended before the workload reached a terminal state"
                )
        public_envelope = {
            "schema_version": TRUSTED_WORKLOAD_RUN_RESULT_SCHEMA,
            "resource_mode": "formal" if formal_resources else "development",
            "initial_card": initial_card,
            "events": events,
            "result": result,
        }
        private_envelope = {
            "schema_version": TRUSTED_WORKLOAD_RUN_AUDIT_SCHEMA,
            "bootstrap_sha256": canonical_sha256(bootstrap),
            "steps_sha256": canonical_sha256(list(steps)),
            "worker_audit": worker.final_audit,
        }
        return public_envelope, private_envelope
    except Exception as exc:
        failure: Any = None
        if worker is not None:
            try:
                failure = worker.failure_audit
            except TrustedWorkloadWorkerError:
                failure = None
        setattr(  # noqa: B010 - the propagated exception type is not fixed.
            exc,
            "trusted_workload_failure_envelope",
            {
                "schema_version": TRUSTED_WORKLOAD_RUN_FAILURE_SCHEMA,
                "failure": {"kind": type(exc).__name__, "message": str(exc)[:4096]},
                "bootstrap_sha256": canonical_sha256(bootstrap),
                "steps_sha256": canonical_sha256(list(steps)),
                "worker_failure_audit": failure,
            },
        )
        raise


def _lowercase_sha256(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256 digest")
    return value


def _absolute_cli_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("path must be absolute")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run one hash-bound single- or multi-RHS workload through the "
            "isolated trusted worker"
        )
    )
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=_absolute_cli_path)
    parser.add_argument("--audit-output", required=True, type=_absolute_cli_path)
    parser.add_argument(
        "--resource-mode",
        required=True,
        choices=("formal", "development"),
        help="formal uses delegated cgroup-v2 evidence; development is non-formal",
    )
    parser.add_argument("--cgroup-parent", type=_absolute_cli_path)
    parser.add_argument("--resource-launcher", type=_absolute_cli_path)
    parser.add_argument(
        "--resource-launcher-sha256", type=_lowercase_sha256
    )
    parser.add_argument("--poll-interval-sec", type=float, default=0.02)
    parser.add_argument("--startup-timeout-sec", type=float, default=60.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    spec_path = args.spec.resolve(strict=True)
    formal = args.resource_mode == "formal"
    if formal and args.cgroup_parent is None:
        parser.error("formal resource mode requires --cgroup-parent")
    if formal and (
        args.resource_launcher is None
        or args.resource_launcher_sha256 is None
    ):
        parser.error(
            "formal resource mode requires a hash-bound --resource-launcher"
        )
    if (args.resource_launcher is None) != (
        args.resource_launcher_sha256 is None
    ):
        parser.error(
            "--resource-launcher and --resource-launcher-sha256 must be paired"
        )
    if not math.isfinite(args.poll_interval_sec) or args.poll_interval_sec <= 0.0:
        parser.error("--poll-interval-sec must be finite and positive")
    if not math.isfinite(args.startup_timeout_sec) or args.startup_timeout_sec <= 0.0:
        parser.error("--startup-timeout-sec must be finite and positive")

    raw, run_spec_sha256 = _load_json_document(spec_path)
    bootstrap, steps = prepare_run_spec(
        raw, source_directory=spec_path.parent
    )
    protected_inputs = [
        spec_path,
        Path(str(bootstrap["matrix_path"])),
        Path(str(bootstrap["rhs_path"])),
    ]
    for backend in bootstrap["backends"]:
        protected_inputs.append(Path(str(backend["executable_path"])))
        protected_inputs.append(Path(str(backend["build_receipt_path"])))
    if args.resource_launcher is not None:
        protected_inputs.append(args.resource_launcher)
    _preflight_output_paths(
        output=args.output,
        audit_output=args.audit_output,
        protected_inputs=protected_inputs,
        overwrite=args.overwrite,
    )
    try:
        public, audit = execute_prepared_run(
            bootstrap=bootstrap,
            steps=steps,
            formal_resources=formal,
            cgroup_parent=args.cgroup_parent,
            resource_launcher_path=args.resource_launcher,
            expected_resource_launcher_sha256=args.resource_launcher_sha256,
            poll_interval_sec=args.poll_interval_sec,
            startup_timeout_sec=args.startup_timeout_sec,
        )
    except Exception as exc:
        failure = getattr(exc, "trusted_workload_failure_envelope", None)
        if isinstance(failure, Mapping):
            _write_json_atomic(args.audit_output, failure, overwrite=args.overwrite)
        raise
    audit = {
        **audit,
        "run_spec_sha256": run_spec_sha256,
        "run_spec_canonical_sha256": canonical_sha256(raw),
    }
    _write_json_atomic(args.audit_output, audit, overwrite=args.overwrite)
    _write_json_atomic(args.output, public, overwrite=args.overwrite)
    return 0


__all__ = [
    "TRUSTED_WORKLOAD_RUN_AUDIT_SCHEMA",
    "TRUSTED_WORKLOAD_RUN_RESULT_SCHEMA",
    "TRUSTED_WORKLOAD_RUN_SPEC_SCHEMA",
    "TrustedWorkloadRunError",
    "execute_prepared_run",
    "main",
    "prepare_run_spec",
]

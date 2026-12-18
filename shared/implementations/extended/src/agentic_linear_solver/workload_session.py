"""Backend-independent state machine for one workload and one experimental arm."""

from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .v3_design import canonical_array_sha256

from .native_session import (
    BackendFactory,
    BackendSession,
    NativeSessionError,
    RHSResult,
    VerifiedSolutionHandle,
    validate_configuration_against_contract,
)
from .workload_contract import (
    WORKLOAD_RECEIPT_SCHEMA,
    CanonicalAction,
    WorkloadContractError,
    WorkloadDescriptor,
    canonical_json,
    canonical_sha256,
    parse_action,
    parse_action_json,
    project_public_card,
)


class SessionPhase(str, Enum):
    READY = "ready"
    EXECUTING = "executing"
    WAITING_FOR_RHS = "waiting_for_rhs"
    FEEDBACK_READY = "feedback_ready"
    TERMINAL = "terminal"


class WorkloadSessionError(RuntimeError):
    """Raised for a trusted-controller misuse, never for a model parse error."""


_FORMAL_MEMORY_METRIC = "cgroup_v2_memory_peak_charge"
_MEMORY_TERMINATIONS = frozenset(
    {"memory_limit", "memory_limit_event", "memory_oom_event"}
)
_TASK_TERMINATIONS = frozenset({"process_limit", "process_limit_event"})
_MONITOR_TERMINATIONS = frozenset(
    {"resource_guard_failure", "resource_monitor_failure"}
)
_RESOURCE_EVIDENCE_KEYS = frozenset(
    {
        "current_bytes",
        "peak_bytes",
        "task_count",
        "elapsed_wall_sec",
        "workload_accounted_sec",
        "scope",
        "formal",
        "method",
        "metric_kind",
    }
)


@dataclass
class _RHSState:
    visible: bool
    attempt_count: int = 0
    accepted: bool = False
    last_status: str | None = None
    last_relative_residual: float | None = None
    last_true_residual_norm: float | None = None
    last_target_residual_norm: float | None = None
    last_quality_ratio: float | None = None
    last_iterations: int | None = None
    last_block_receipt_ordinal: int | None = None
    last_setup_receipt_ordinal: int | None = None
    last_action_receipt_ordinal: int | None = None
    solution_handle: VerifiedSolutionHandle | None = None
    private_solution_values: np.ndarray | None = None


@dataclass
class _ActiveSetup:
    backend: str
    numerical_fingerprint_sha256: str
    setup_id: str
    setup_receipt_ordinal: int
    configuration: dict[str, Any]
    rhs_per_setup: int
    used_rhs_attempts: int

    @property
    def remaining_rhs_attempts(self) -> int:
        return self.rhs_per_setup - self.used_rhs_attempts


@dataclass
class _ActionProgress:
    action: CanonicalAction
    action_configuration: dict[str, Any]
    setup_fingerprint_sha256: str
    target_ordinals: tuple[int, ...]
    next_target_index: int
    action_receipt_ordinal: int
    active_wall_sec: float = 0.0
    idle_started_monotonic: float | None = None


class WorkloadSession:
    """Execute typed RHS groups while retaining at most one live setup.

    The session is scoped to one workload and one policy arm.  A decision group
    may wait across stream arrivals; no new proposal is consumed until the
    declared ``decision_rhs_count`` has completed or a terminal backend failure
    ends the group.
    """

    def __init__(
        self,
        descriptor: WorkloadDescriptor,
        backend_factories: Sequence[BackendFactory],
        *,
        monotonic: Callable[[], float] = time.monotonic,
        private_solution_export_path: Path | None = None,
        initial_q_sequence_position: int = 0,
        enable_q_cross_matrix_reuse: bool = False,
    ) -> None:
        factories: dict[str, BackendFactory] = {}
        for factory in backend_factories:
            backend_id = factory.capabilities.backend_id
            if backend_id in factories:
                raise WorkloadSessionError(f"duplicate backend {backend_id!r}")
            factories[backend_id] = factory
        if not factories:
            raise WorkloadSessionError("at least one backend factory is required")
        self.descriptor = descriptor
        if type(enable_q_cross_matrix_reuse) is not bool:
            raise WorkloadSessionError(
                "enable_q_cross_matrix_reuse must be boolean"
            )
        self._enable_q_cross_matrix_reuse = enable_q_cross_matrix_reuse
        self._private_solution_export_path = private_solution_export_path
        if private_solution_export_path is not None:
            if (
                not private_solution_export_path.is_absolute()
                or not private_solution_export_path.parent.is_dir()
                or private_solution_export_path.is_symlink()
            ):
                raise WorkloadSessionError(
                    "private solution export path must be an absolute non-symlink path"
                )
        self._monotonic = monotonic
        self._factories = factories
        self._imported_verified_handles: dict[int, VerifiedSolutionHandle] = {}
        self._imported_verified_backend: str | None = None
        for backend_id, factory in factories.items():
            imported = dict(getattr(factory, "imported_verified_solutions", {}))
            if not imported:
                continue
            if self._imported_verified_backend is not None:
                raise WorkloadSessionError(
                    "verified initial guesses may be imported by only one backend"
                )
            self._imported_verified_backend = backend_id
            self._imported_verified_handles = {
                int(ordinal): item[0] for ordinal, item in imported.items()
            }
        self._rhs = [
            _RHSState(visible=index < descriptor.initially_available_rhs)
            for index in range(descriptor.rhs_count)
        ]
        self._end_of_stream_announced = descriptor.arrival_mode == "batch" or (
            descriptor.expose_total_rhs
            and descriptor.initially_available_rhs == descriptor.rhs_count
        )
        self._phase = SessionPhase.READY
        self._terminal_reason: str | None = None
        self._proposal_used = 0
        self._action_used = 0
        self._rhs_attempt_used = 0
        self._setup_build_used = 0
        self._native_call_used = 0
        self._active_setup: _ActiveSetup | None = None
        self._backend_session: BackendSession | None = None
        self._backend_session_id: str | None = None
        self._current_action: _ActionProgress | None = None
        self._action_hook_open = False
        self._action_wall_started: float | None = None
        self._action_component_sec_at_start: float | None = None
        self._workload_wall_started = self._monotonic()
        if (
            isinstance(initial_q_sequence_position, bool)
            or not isinstance(initial_q_sequence_position, int)
            or initial_q_sequence_position < 0
        ):
            raise WorkloadSessionError(
                "initial_q_sequence_position must be a nonnegative integer"
            )
        self._q_sequence_position = initial_q_sequence_position
        self._q_prior_operator_sha256: str | None = None
        self._worker_action_wall_sec = 0.0
        self._retained_idle_sec = 0.0
        self._last_verified_handle: VerifiedSolutionHandle | None = None
        self._last_verified_backend: str | None = None
        self._latest_action_receipt_ordinal: int | None = None
        self._latest_action_public: dict[str, Any] | None = None
        self._latest_action_outcome: str | None = None
        self._latest_action_failure: dict[str, Any] | None = None
        self._latest_action_cost_start: dict[str, float] | None = None
        self._latest_action_worker_wall_start: float | None = None
        self._latest_action_time_delta: dict[str, float] | None = None
        self._public_blocks: list[dict[str, Any]] = []
        self._cost = {
            "preprocess_sec": 0.0,
            "setup_sec": 0.0,
            "solve_sec": 0.0,
            "verify_sec": 0.0,
            "transfer_sec": 0.0,
            "unattributed_sec": 0.0,
        }
        self._peak_memory_bytes: int | None = None
        self._current_memory_bytes: int | None = None
        self._resource_task_count: int | None = None
        self._resource_elapsed_wall_sec: float | None = None
        self._resource_workload_accounted_sec: float | None = None
        self._memory_metric_kind: str | None = None
        self._backend_native_peak_rss_bytes: int | None = None
        self._peak_memory_all_formal: bool | None = None
        self._memory_evidence_methods: set[str] = set()
        self._receipts: list[dict[str, Any]] = []
        self._append_receipt(
            "session_bound",
            {
                "descriptor_sha256": descriptor.descriptor_sha256,
                "execution_contract_sha256": descriptor.execution_contract_sha256,
                "backend_builds": {
                    name: factory.capabilities.build_identity_sha256
                    for name, factory in sorted(factories.items())
                },
                "configuration_contracts": {
                    name: factory.capabilities.configuration_contract_sha256
                    for name, factory in sorted(factories.items())
                },
            },
            state_before={"phase": "created"},
        )

    @property
    def phase(self) -> SessionPhase:
        return self._phase

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    @property
    def private_receipts(self) -> tuple[dict[str, Any], ...]:
        """Private audit receipts; never place these in a model prompt."""

        return tuple(self._json_clone(row) for row in self._receipts)

    @staticmethod
    def _json_clone(value: Mapping[str, Any]) -> dict[str, Any]:
        # Receipt callers must not be able to mutate the append-only in-memory
        # chain through a nested dict/list returned by this API.
        return json.loads(
            json.dumps(
                dict(value),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
        )

    @property
    def state_sha256(self) -> str:
        return canonical_sha256(self._private_state())

    @property
    def numerical_accounted_sec(self) -> float:
        return self._current_worker_action_wall_sec()

    def advance_q_position(
        self,
        descriptor: WorkloadDescriptor,
        backend_factories: Sequence[BackendFactory],
        *,
        target_sequence_position: int,
        recycle_dimension: int,
    ) -> dict[str, Any]:
        """Reset the public unit while retaining one verified native Q setup."""

        if (
            self._phase not in {SessionPhase.FEEDBACK_READY, SessionPhase.TERMINAL}
            or self._current_action is not None
            or self._action_hook_open
            or self._active_setup is None
            or self._backend_session is None
            or self._backend_session_id is None
        ):
            raise WorkloadSessionError(
                "Q position advance requires completed accepted feedback and one retained setup"
            )
        if not all(state.accepted for state in self._rhs):
            raise WorkloadSessionError(
                "Q position advance requires verifier acceptance for every current RHS"
            )
        if (
            target_sequence_position != self._q_sequence_position + 1
            or descriptor.coordinate_system_sha256
            != self.descriptor.coordinate_system_sha256
            or descriptor.rhs_count != self.descriptor.rhs_count
            or descriptor.operator_sha256 == self.descriptor.operator_sha256
        ):
            raise WorkloadSessionError(
                "Q position advance descriptor is not the immediate compatible successor"
            )
        factories: dict[str, BackendFactory] = {}
        for factory in backend_factories:
            backend_id = factory.capabilities.backend_id
            if backend_id in factories:
                raise WorkloadSessionError(f"duplicate backend {backend_id!r}")
            factories[backend_id] = factory
        backend = self._backend_session_id
        next_factory = factories.get(backend)
        current_factory = self._factories.get(backend)
        if next_factory is None or current_factory is None:
            raise WorkloadSessionError(
                "Q position advance must retain the active backend"
            )
        if (
            next_factory.capabilities.build_identity_sha256
            != current_factory.capabilities.build_identity_sha256
            or next_factory.capabilities.configuration_contract_sha256
            != current_factory.capabilities.configuration_contract_sha256
        ):
            raise WorkloadSessionError(
                "Q position advance changed the native build or configuration contract"
            )
        advance = getattr(self._backend_session, "advance_matrix", None)
        if not callable(advance):
            raise WorkloadSessionError(
                "active backend does not implement cross-matrix setup reuse"
            )
        previous_descriptor = self.descriptor
        previous_cost = dict(self._cost)
        prior_verified_handles = {
            ordinal: state.solution_handle
            for ordinal, state in enumerate(self._rhs)
            if state.accepted and state.solution_handle is not None
        }
        before = self._private_state()
        try:
            native_receipt = advance(
                factory=next_factory,
                workload=descriptor,
                target_sequence_position=target_sequence_position,
                recycle_dimension=recycle_dimension,
            )
        except NativeSessionError as exc:
            self._discard_backend_session()
            raise WorkloadSessionError(
                f"native Q position advance failed closed: {exc}"
            ) from exc

        active = self._active_setup
        active.numerical_fingerprint_sha256 = canonical_sha256(
            {
                "operator_sha256": descriptor.operator_sha256,
                "coordinate_system_sha256": descriptor.coordinate_system_sha256,
                "backend": backend,
                "build_identity_sha256": next_factory.capabilities.build_identity_sha256,
                "configuration_contract_sha256": (
                    next_factory.capabilities.configuration_contract_sha256
                ),
                "configuration": dict(active.configuration),
            }
        )
        active.used_rhs_attempts = 0
        self.descriptor = descriptor
        self._q_prior_operator_sha256 = previous_descriptor.operator_sha256
        self._factories = factories
        self._imported_verified_handles = prior_verified_handles
        self._imported_verified_backend = backend
        self._rhs = [
            _RHSState(visible=index < descriptor.initially_available_rhs)
            for index in range(descriptor.rhs_count)
        ]
        self._end_of_stream_announced = descriptor.arrival_mode == "batch" or (
            descriptor.expose_total_rhs
            and descriptor.initially_available_rhs == descriptor.rhs_count
        )
        self._phase = SessionPhase.READY
        self._terminal_reason = None
        self._proposal_used = 0
        self._action_used = 0
        self._rhs_attempt_used = 0
        self._setup_build_used = 0
        self._native_call_used = 0
        self._current_action = None
        self._workload_wall_started = self._monotonic()
        self._worker_action_wall_sec = 0.0
        self._retained_idle_sec = 0.0
        self._latest_action_receipt_ordinal = None
        self._latest_action_public = None
        self._latest_action_outcome = None
        self._latest_action_failure = None
        self._latest_action_cost_start = None
        self._latest_action_worker_wall_start = None
        self._latest_action_time_delta = None
        self._public_blocks = []
        self._cost = {
            "preprocess_sec": float(native_receipt["assembly_time_sec"]),
            "setup_sec": 0.0,
            "solve_sec": 0.0,
            "verify_sec": 0.0,
            "transfer_sec": 0.0,
            "unattributed_sec": 0.0,
        }
        self._q_sequence_position = target_sequence_position
        receipt = self._append_receipt(
            "q_matrix_advanced",
            {
                "source_descriptor_sha256": previous_descriptor.descriptor_sha256,
                "target_descriptor_sha256": descriptor.descriptor_sha256,
                "source_operator_sha256": previous_descriptor.operator_sha256,
                "target_operator_sha256": descriptor.operator_sha256,
                "target_sequence_position": target_sequence_position,
                "setup_reused": True,
                "setup_source_matrix_sha256": native_receipt[
                    "setup_source_matrix_sha256"
                ],
                "krylov_recycle_dimension_requested": recycle_dimension,
                "krylov_recycle_dimension_available": native_receipt[
                    "krylov_recycle_dimension_available"
                ],
                "previous_position_cost": previous_cost,
            },
            state_before=before,
        )
        return {
            "schema_version": "autopcg-public-q-matrix-advance-v1",
            "event_kind": "q_matrix_advanced",
            "sequence_position": target_sequence_position,
            "setup_reused": True,
            "krylov_recycling_requested": recycle_dimension > 0,
            "receipt_sha256": receipt["receipt_sha256"],
            "public_card": self.public_card(),
        }

    def export_verified_solution_bundle(self) -> dict[str, Any]:
        """Write verifier-accepted solution vectors to the private bound path."""

        destination = self._private_solution_export_path
        if destination is None:
            raise WorkloadSessionError("private solution export is not configured")
        n = int(self.descriptor.public_problem["n"])
        values = np.zeros((self.descriptor.rhs_count, n), dtype=np.float64)
        accepted_mask: list[bool] = []
        receipt_sha256s: list[str | None] = []
        for ordinal, state in enumerate(self._rhs):
            available = bool(
                state.accepted
                and state.solution_handle is not None
                and state.private_solution_values is not None
            )
            accepted_mask.append(available)
            receipt_sha256s.append(
                state.solution_handle.source_receipt_sha256
                if available and state.solution_handle is not None
                else None
            )
            if not available:
                continue
            vector = np.asarray(state.private_solution_values, dtype=np.float64)
            if vector.shape != (n,) or not np.all(np.isfinite(vector)):
                raise WorkloadSessionError(
                    f"private verified solution {ordinal} has invalid shape or values"
                )
            values[ordinal] = vector
        if not any(accepted_mask):
            raise WorkloadSessionError("there is no exportable verified solution")

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                np.save(output, values, allow_pickle=False)
                output.flush()
                os.fsync(output.fileno())
            os.chmod(temporary_path, 0o600)
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        digest = hashlib.sha256()
        with destination.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "schema_version": "autopcg-private-verified-solution-bundle-v1",
            "path": str(destination),
            "file_sha256": digest.hexdigest(),
            "array_sha256": canonical_array_sha256(values),
            "shape": [self.descriptor.rhs_count, n],
            "accepted_mask": accepted_mask,
            "source_receipt_sha256s": receipt_sha256s,
            "operator_sha256": self.descriptor.operator_sha256,
            "coordinate_system_sha256": self.descriptor.coordinate_system_sha256,
        }

    def _remaining_budget(self) -> dict[str, int]:
        budget = self.descriptor.budget
        return {
            "proposals": budget.proposal_limit - self._proposal_used,
            "actions": budget.action_limit - self._action_used,
            "rhs_attempts": budget.rhs_attempt_limit - self._rhs_attempt_used,
            "setup_builds": budget.setup_build_limit - self._setup_build_used,
            "native_calls": budget.native_call_limit - self._native_call_used,
        }

    def coverage_value(self) -> float:
        weights = self.descriptor.coverage.weights
        accepted = sum(
            weights[index] for index, state in enumerate(self._rhs) if state.accepted
        )
        return float(accepted / sum(weights))

    def coverage_satisfied(self) -> bool:
        if (
            self.descriptor.arrival_mode == "stream"
            and not self.descriptor.expose_total_rhs
            and not self._end_of_stream_announced
        ):
            # Before EOS, success/failure must not depend on the private RHS
            # horizon.  Otherwise an identical visible prefix can reveal K by
            # terminating for one hidden sequence but not another.
            return False
        return self.coverage_value() >= self.descriptor.coverage.threshold

    def _public_coverage_value(self) -> float | None:
        if self.descriptor.expose_total_rhs or self._end_of_stream_announced:
            return self.coverage_value()
        return None

    def _private_state(self) -> dict[str, Any]:
        active = self._active_setup
        current = self._current_action
        return {
            "descriptor_sha256": self.descriptor.descriptor_sha256,
            "phase": self._phase.value,
            "terminal_reason": self._terminal_reason,
            "end_of_stream_announced": self._end_of_stream_announced,
            "used_budget": {
                "proposals": self._proposal_used,
                "actions": self._action_used,
                "rhs_attempts": self._rhs_attempt_used,
                "setup_builds": self._setup_build_used,
                "native_calls": self._native_call_used,
            },
            "rhs": [
                {
                    "ordinal": index,
                    "visible": state.visible,
                    "attempt_count": state.attempt_count,
                    "accepted": state.accepted,
                    "last_status": state.last_status,
                    "last_relative_residual": state.last_relative_residual,
                    "last_true_residual_norm": state.last_true_residual_norm,
                    "last_target_residual_norm": state.last_target_residual_norm,
                    "last_quality_ratio": state.last_quality_ratio,
                    "last_iterations": state.last_iterations,
                    "last_block_receipt_ordinal": state.last_block_receipt_ordinal,
                    "last_setup_receipt_ordinal": state.last_setup_receipt_ordinal,
                    "last_action_receipt_ordinal": state.last_action_receipt_ordinal,
                    "solution_handle": (
                        None
                        if state.solution_handle is None
                        else state.solution_handle.private_metadata()
                    ),
                }
                for index, state in enumerate(self._rhs)
            ],
            "active_setup": (
                None
                if active is None
                else {
                    "backend": active.backend,
                    "numerical_fingerprint_sha256": active.numerical_fingerprint_sha256,
                    "setup_id": active.setup_id,
                    "setup_receipt_ordinal": active.setup_receipt_ordinal,
                    "configuration": dict(active.configuration),
                    "rhs_per_setup": active.rhs_per_setup,
                    "used_rhs_attempts": active.used_rhs_attempts,
                }
            ),
            "current_action": (
                None
                if current is None
                else {
                    "action": current.action.metadata(),
                    "setup_fingerprint_sha256": current.setup_fingerprint_sha256,
                    "target_ordinals": list(current.target_ordinals),
                    "next_target_index": current.next_target_index,
                    "action_receipt_ordinal": current.action_receipt_ordinal,
                    "active_wall_sec": current.active_wall_sec,
                    "idle_started": current.idle_started_monotonic is not None,
                }
            ),
            "action_hook_open": self._action_hook_open,
            "last_verified_handle": (
                None
                if self._last_verified_handle is None
                else self._last_verified_handle.private_metadata()
            ),
            "latest_action_receipt_ordinal": self._latest_action_receipt_ordinal,
            "latest_action_public": (
                None
                if self._latest_action_public is None
                else json.loads(json.dumps(self._latest_action_public))
            ),
            "latest_action_outcome": self._latest_action_outcome,
            "latest_action_failure": (
                None
                if self._latest_action_failure is None
                else dict(self._latest_action_failure)
            ),
            "coverage": self.coverage_value(),
            "cost": dict(self._cost),
            "peak_memory_bytes": self._peak_memory_bytes,
            "current_memory_bytes": self._current_memory_bytes,
            "resource_task_count": self._resource_task_count,
            "resource_elapsed_wall_sec": self._resource_elapsed_wall_sec,
            "resource_workload_accounted_sec": (
                self._resource_workload_accounted_sec
            ),
            "memory_metric_kind": self._memory_metric_kind,
            "backend_native_peak_rss_bytes": self._backend_native_peak_rss_bytes,
            "peak_memory_all_formal": self._peak_memory_all_formal,
            "memory_evidence_methods": sorted(self._memory_evidence_methods),
            "public_blocks": json.loads(json.dumps(self._public_blocks)),
            "worker_action_wall_sec": self._worker_action_wall_sec,
            "retained_idle_sec": self._retained_idle_sec,
        }

    def _public_state(self) -> dict[str, Any]:
        visible = sum(state.visible for state in self._rhs)
        public_rhs = (
            self._rhs
            if self.descriptor.expose_total_rhs or self._end_of_stream_announced
            else [state for state in self._rhs if state.visible]
        )
        accepted = sum(state.accepted for state in public_rhs)
        failed = sum(
            state.attempt_count > 0 and not state.accepted for state in public_rhs
        )
        pending = sum(state.attempt_count == 0 for state in public_rhs)
        active = self._active_setup
        return {
            "phase": self._phase.value,
            "available_rhs": visible,
            "end_of_stream": self._end_of_stream_announced,
            "accepted_rhs": accepted,
            "failed_rhs": failed,
            "pending_rhs": pending,
            "coverage": (
                self.coverage_value()
                if self.descriptor.expose_total_rhs
                or self._end_of_stream_announced
                else None
            ),
            "rhs_summary": self.descriptor.public_rhs_summary(visible),
            "next_rhs_context": self._next_rhs_context(),
            "previous_verified_available": (
                bool(self._imported_verified_handles)
                or (
                    self._last_verified_handle is not None
                    and self._last_verified_backend == self._backend_session_id
                )
            ),
            "previous_verified_backend": (
                self._imported_verified_backend
                if self._imported_verified_handles
                else self._last_verified_backend
                if self._last_verified_handle is not None
                and self._last_verified_backend == self._backend_session_id
                else None
            ),
            "active_setup": (
                None
                if active is None
                else {
                    "backend": active.backend,
                    "rhs_per_setup": active.rhs_per_setup,
                    "used_rhs_attempts": active.used_rhs_attempts,
                    "remaining_rhs_attempts": active.remaining_rhs_attempts,
                }
            ),
            "remaining_budget": self._remaining_budget(),
            "feedback": self._public_feedback(),
        }

    def _next_rhs_context(self) -> dict[str, Any]:
        """Expose only bounded heads of the already-visible RHS queues."""

        previous = (
            None
            if self._last_verified_handle is None
            else self._last_verified_handle.rhs_ordinal
        )

        def context_for(ordinal: int | None) -> dict[str, Any] | None:
            if ordinal is None:
                return None
            state = self._rhs[ordinal]
            adjacent = previous is not None and ordinal == previous + 1
            pair_index = ordinal - 1
            return {
                "rhs_ordinal": ordinal,
                "rhs_l2_norm": self.descriptor.rhs_l2_norms[ordinal],
                "attempt_count": state.attempt_count,
                "last_status": state.last_status,
                "last_quality_ratio": state.last_quality_ratio,
                "last_iterations": state.last_iterations,
                "adjacent_to_previous_verified": adjacent,
                "cosine_similarity_to_previous_verified": (
                    self.descriptor.rhs_adjacent_cosine_similarities[pair_index]
                    if adjacent
                    else None
                ),
                "normalized_l2_difference_to_previous_verified": (
                    self.descriptor.rhs_adjacent_normalized_l2_differences[
                        pair_index
                    ]
                    if adjacent
                    else None
                ),
            }

        visible = [
            ordinal for ordinal, state in enumerate(self._rhs) if state.visible
        ]
        pending = next(
            (ordinal for ordinal in visible if self._rhs[ordinal].attempt_count == 0),
            None,
        )
        failed = next(
            (
                ordinal
                for ordinal in visible
                if self._rhs[ordinal].attempt_count > 0
                and not self._rhs[ordinal].accepted
            ),
            None,
        )
        unsatisfied = next(
            (ordinal for ordinal in visible if not self._rhs[ordinal].accepted),
            None,
        )
        return {
            "previous_verified_rhs_ordinal": previous,
            "selector_heads": {
                "pending_in_order": context_for(pending),
                "failed_in_order": context_for(failed),
                "unsatisfied_in_order": context_for(unsatisfied),
            },
        }

    @staticmethod
    def _numeric_summary(values: Sequence[int | float]) -> dict[str, Any]:
        finite = sorted(float(value) for value in values if math.isfinite(float(value)))
        if not finite:
            return {"count": 0, "min": None, "median": None, "max": None, "mean": None}
        midpoint = len(finite) // 2
        median = (
            finite[midpoint]
            if len(finite) % 2
            else (finite[midpoint - 1] + finite[midpoint]) / 2.0
        )
        return {
            "count": len(finite),
            "min": finite[0],
            "median": median,
            "max": finite[-1],
            "mean": sum(finite) / len(finite),
        }

    def _compute_latest_action_time_delta(self) -> dict[str, float] | None:
        """Return a self-contained cost delta for the latest accepted action."""

        starts = self._latest_action_cost_start
        wall_start = self._latest_action_worker_wall_start
        if starts is None or wall_start is None:
            return None
        components = {
            name: max(0.0, float(value) - float(starts.get(name, 0.0)))
            for name, value in self._cost.items()
        }
        return {
            **components,
            "numerical_accounted_sec": sum(components.values()),
            "worker_action_wall_sec": max(
                0.0,
                self._current_worker_action_wall_sec() - wall_start,
            ),
        }

    def _freeze_latest_action_time_delta(self) -> None:
        if self._latest_action_time_delta is not None:
            return
        delta = self._compute_latest_action_time_delta()
        if delta is not None:
            self._latest_action_time_delta = delta

    def _public_feedback(self) -> dict[str, Any]:
        """Bounded verified history supplied to the next agent decision."""

        attempted = [state for state in self._rhs if state.visible and state.attempt_count]
        memory_limit = self.descriptor.budget.rss_limit_bytes
        current_headroom = (
            None
            if memory_limit is None or self._current_memory_bytes is None
            else max(0, memory_limit - self._current_memory_bytes)
        )
        peak_headroom = (
            None
            if memory_limit is None or self._peak_memory_bytes is None
            else max(0, memory_limit - self._peak_memory_bytes)
        )
        status_counts: dict[str, int] = {}
        for state in attempted:
            status = state.last_status or "unknown"
            status_counts[status] = status_counts.get(status, 0) + 1
        latest_action_ordinal = self._latest_action_receipt_ordinal
        latest_states = (
            []
            if latest_action_ordinal is None
            else [
                state
                for state in attempted
                if state.last_action_receipt_ordinal == latest_action_ordinal
            ]
        )
        latest_status_counts: dict[str, int] = {}
        for state in latest_states:
            status = state.last_status or "unknown"
            latest_status_counts[status] = latest_status_counts.get(status, 0) + 1
        latest_block = next(
            (
                block
                for block in reversed(self._public_blocks)
                if block["action_receipt_ordinal"] == latest_action_ordinal
            ),
            None,
        )
        latest_action_time = (
            self._latest_action_time_delta
            if self._latest_action_time_delta is not None
            else self._compute_latest_action_time_delta()
        )
        return {
            "schema_version": "autopcg-public-workload-feedback-v1",
            "attempted_rhs_count": len(attempted),
            "status_counts": dict(sorted(status_counts.items())),
            "quality_ratio": self._numeric_summary(
                [
                    state.last_quality_ratio
                    for state in attempted
                    if state.last_quality_ratio is not None
                ]
            ),
            "iterations": self._numeric_summary(
                [
                    state.last_iterations
                    for state in attempted
                    if state.last_iterations is not None
                ]
            ),
            "latest_action": {
                "action": (
                    None
                    if self._latest_action_public is None
                    else json.loads(json.dumps(self._latest_action_public))
                ),
                "outcome": self._latest_action_outcome,
                "failure": (
                    None
                    if self._latest_action_failure is None
                    else dict(self._latest_action_failure)
                ),
                "attempted_rhs_count": len(latest_states),
                "accepted_rhs_count": sum(state.accepted for state in latest_states),
                "status_counts": dict(sorted(latest_status_counts.items())),
                "quality_ratio": self._numeric_summary(
                    [
                        state.last_quality_ratio
                        for state in latest_states
                        if state.last_quality_ratio is not None
                    ]
                ),
                "iterations": self._numeric_summary(
                    [
                        state.last_iterations
                        for state in latest_states
                        if state.last_iterations is not None
                    ]
                ),
                "time": (
                    None
                    if latest_action_time is None
                    else dict(latest_action_time)
                ),
            },
            "latest_native_block": (
                None
                if latest_block is None
                else {
                    "rhs_count": len(latest_block["rhs_ordinals"]),
                    "time": dict(latest_block["time"]),
                    "native_process_peak_rss_bytes": latest_block[
                        "native_process_peak_rss_bytes"
                    ],
                }
            ),
            "cost_so_far": {
                **dict(self._cost),
                "numerical_accounted_sec": self.numerical_accounted_sec,
                "worker_action_wall_sec": self._current_worker_action_wall_sec(),
            },
            "memory": {
                "current_bytes": self._current_memory_bytes,
                "peak_bytes": self._peak_memory_bytes,
                "current_headroom_bytes": current_headroom,
                "peak_headroom_bytes": peak_headroom,
                "scope": self.descriptor.budget.rss_scope,
                "metric_kind": self._memory_metric_kind,
                "evidence_formal": self._peak_memory_all_formal is True,
                "task_count": self._resource_task_count,
                "elapsed_wall_sec": self._resource_elapsed_wall_sec,
                "workload_accounted_sec": (
                    self._resource_workload_accounted_sec
                ),
            },
            "backend_native_process_peak_rss_bytes": (
                self._backend_native_peak_rss_bytes
            ),
        }

    def public_card(self) -> dict[str, Any]:
        capabilities = [
            factory.capabilities.public_metadata()
            for _, factory in sorted(self._factories.items())
            if not (
                factory.capabilities.legacy_single_rhs_only
                and (
                    self.descriptor.rhs_count != 1
                    or (
                        self.descriptor.arrival_mode == "stream"
                        and not self.descriptor.expose_total_rhs
                    )
                )
            )
        ]
        return project_public_card(
            self.descriptor,
            state=self._public_state(),
            capabilities=capabilities,
        )

    def _append_receipt(
        self,
        event_kind: str,
        payload: Mapping[str, Any],
        *,
        state_before: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        before = dict(state_before) if state_before is not None else self._private_state()
        previous = (
            self._receipts[-1]["receipt_sha256"]
            if self._receipts
            else "0" * 64
        )
        unsigned = {
            "schema_version": WORKLOAD_RECEIPT_SCHEMA,
            "receipt_ordinal": len(self._receipts),
            "previous_receipt_sha256": previous,
            "event_kind": event_kind,
            "state_before_sha256": canonical_sha256(before),
            "state_after_sha256": canonical_sha256(self._private_state()),
            "payload": dict(payload),
        }
        receipt = {**unsigned, "receipt_sha256": canonical_sha256(unsigned)}
        stored = self._json_clone(receipt)
        self._receipts.append(stored)
        return self._json_clone(stored)

    def _last_receipt(self) -> dict[str, Any]:
        if not self._receipts:
            raise WorkloadSessionError("receipt chain is unexpectedly empty")
        return self._json_clone(self._receipts[-1])

    def _public_event(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        """Project a receipt to evidence that cannot expose handles or hashes."""

        event_kind = str(receipt["event_kind"])
        private_payload = dict(receipt.get("payload") or {})
        allowed_payload_keys: dict[str, tuple[str, ...]] = {
            "proposal_rejected": ("failure_type",),
            "policy_stopped": ("coverage", "coverage_satisfied"),
            "setup_failed": ("stage", "failure_type", "infrastructure_failure"),
            "setup_drop_failed": (
                "stage",
                "failure_type",
                "infrastructure_failure",
            ),
            "native_block_failed": (
                "stage",
                "failure_type",
                "infrastructure_failure",
            ),
            "action_boundary_failed": (
                "stage",
                "failure_type",
                "infrastructure_failure",
            ),
            "group_completed": (
                "attempted_count",
                "accepted_count",
                "coverage",
                "coverage_satisfied",
            ),
            "resource_limit_exceeded": (
                "failure_type",
                "peak_memory_bytes",
                "memory_metric_kind",
                "numerical_accounted_sec",
            ),
            "resource_evidence_recorded": (
                "current_bytes",
                "peak_bytes",
                "task_count",
                "elapsed_wall_sec",
                "workload_accounted_sec",
                "scope",
                "formal",
                "method",
                "metric_kind",
            ),
            "action_waiting_for_rhs": ("completed_in_group",),
            "budget_exhausted": ("failure_type", "completed_in_group"),
        }
        keys = allowed_payload_keys.get(event_kind, ())
        return {
            "schema_version": "autopcg-public-session-event-v1",
            "receipt_ordinal": int(receipt["receipt_ordinal"]),
            "event_kind": event_kind,
            "phase": self._phase.value,
            "payload": {
                key: private_payload[key] for key in keys if key in private_payload
            },
        }

    def _finish_if_no_future_proposal(self) -> None:
        if self.coverage_satisfied():
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "coverage_satisfied"
            return
        remaining = self._remaining_budget()
        if remaining["proposals"] <= 0:
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "proposal_budget_exhausted"
        elif remaining["actions"] <= 0:
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "action_budget_exhausted"
        elif remaining["rhs_attempts"] <= 0:
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "rhs_attempt_budget_exhausted"
        elif remaining["native_calls"] <= 0:
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "native_call_budget_exhausted"
        else:
            self._phase = SessionPhase.FEEDBACK_READY

    def _terminal_resource_reason(self) -> str | None:
        budget = self.descriptor.budget
        if (
            budget.rss_limit_bytes is not None
            and self._peak_memory_bytes is not None
            and self._peak_memory_bytes > budget.rss_limit_bytes
        ):
            return f"{budget.rss_scope}_memory_limit_exceeded"
        if budget.deadline_scope != "no_time_budget":
            internal_deadline_elapsed = (
                self._monotonic() - self._workload_wall_started
                if budget.deadline_scope == "end_to_end"
                else self._current_worker_action_wall_sec()
            )
            external_deadline_elapsed = (
                self._resource_elapsed_wall_sec
                if budget.deadline_scope == "end_to_end"
                else self._resource_workload_accounted_sec
            )
            deadline_elapsed = max(
                internal_deadline_elapsed,
                0.0
                if external_deadline_elapsed is None
                else external_deadline_elapsed,
            )
            if (
                budget.workload_timeout_sec is not None
                and deadline_elapsed > budget.workload_timeout_sec
            ):
                return "workload_timeout_exceeded"
        current = self._current_action
        if current is not None and budget.action_timeout_sec is not None:
            live = current.active_wall_sec
            if self._action_hook_open and self._action_wall_started is not None:
                live += max(0.0, self._monotonic() - self._action_wall_started)
            if live > budget.action_timeout_sec:
                return "action_timeout_exceeded"
        return None

    def _native_resource_failure_reason(self, failure_type: str) -> str | None:
        """Map a backend guard failure to one terminal workload outcome.

        A native process killed by a memory/task/time guard cannot safely be
        reused.  Treating that event as an ordinary failed action would also
        let a policy evade a fixed resource contract by repeatedly opening new
        solver sessions.
        """

        if failure_type in _MEMORY_TERMINATIONS:
            return f"{self.descriptor.budget.rss_scope}_memory_limit_exceeded"
        if failure_type in _TASK_TERMINATIONS:
            return "resource_task_limit_exceeded"
        if failure_type == "action_timeout":
            return "action_timeout_exceeded"
        if failure_type == "workload_timeout":
            return "workload_timeout_exceeded"
        if failure_type in _MONITOR_TERMINATIONS:
            return "resource_monitor_failure"
        return None

    def _setup_fingerprint(
        self, backend: str, configuration: Mapping[str, Any]
    ) -> str:
        capability = self._factories[backend].capabilities
        return canonical_sha256(
            {
                "operator_sha256": self.descriptor.operator_sha256,
                "coordinate_system_sha256": self.descriptor.coordinate_system_sha256,
                "backend": backend,
                "build_identity_sha256": capability.build_identity_sha256,
                "configuration_contract_sha256": (
                    capability.configuration_contract_sha256
                ),
                "configuration": dict(configuration),
            }
        )

    def _candidate_ordinals(self, action: CanonicalAction) -> tuple[int, ...]:
        if action.decision_mode == "until_eos":
            return tuple(range(len(self._rhs)))
        allow_future = (
            self.descriptor.arrival_mode == "batch"
            or self.descriptor.expose_total_rhs
        )
        output: list[int] = []
        for ordinal, state in enumerate(self._rhs):
            if not allow_future and not state.visible:
                continue
            if action.rhs_selector == "pending_in_order" and state.attempt_count == 0:
                output.append(ordinal)
            elif (
                action.rhs_selector == "failed_in_order"
                and state.visible
                and state.attempt_count > 0
                and not state.accepted
            ):
                output.append(ordinal)
            elif action.rhs_selector == "unsatisfied_in_order" and not state.accepted:
                output.append(ordinal)
        return tuple(output)

    @staticmethod
    def _schedule_costs(
        *,
        rhs_count: int,
        rhs_per_setup: int,
        native_block_size: int,
        initial_setup_capacity: int,
        initial_setup_exists: bool,
    ) -> tuple[int, int]:
        remaining = rhs_count
        setup_builds = 0
        native_calls = 0
        capacity = initial_setup_capacity if initial_setup_exists else 0
        while remaining > 0:
            if capacity <= 0:
                setup_builds += 1
                capacity = rhs_per_setup
            chunk = min(remaining, capacity)
            native_calls += int(math.ceil(chunk / native_block_size))
            remaining -= chunk
            capacity -= chunk
        return setup_builds, native_calls

    def _validate_action(
        self, action: CanonicalAction
    ) -> tuple[dict[str, Any], str, tuple[int, ...], int | None, int | None]:
        if action.kind != "execute":
            raise WorkloadContractError("only execute actions may enter numerical validation")
        backend = str(action.backend)
        factory = self._factories.get(backend)
        if factory is None:
            raise WorkloadContractError("solver backend is unavailable")
        capability = factory.capabilities
        if capability.legacy_single_rhs_only and self.descriptor.rhs_count != 1:
            raise WorkloadContractError("legacy backend is available only when K=1")
        contracted = validate_configuration_against_contract(
            dict(action.configuration or {}), capability.configuration_contract
        )
        validated = dict(
            factory.validate_configuration(contracted)
        )
        if canonical_sha256(validated) != canonical_sha256(
            dict(action.configuration or {})
        ):
            raise WorkloadContractError(
                "backend configuration validation must not insert or transform fields"
            )
        if action.initial_guess not in capability.supported_initial_guesses:
            raise WorkloadContractError("initial_guess is unsupported by this backend")
        if action.initial_guess in {
            "previous_verified",
            "previous_verified_else_zero",
        }:
            if action.native_rhs_block_size != 1:
                raise WorkloadContractError(
                    "verified warm starts require native_rhs_block_size=1"
                )
        if action.initial_guess == "previous_verified":
            if self._last_verified_handle is None and not self._imported_verified_handles:
                raise WorkloadContractError(
                    "previous_verified requires an existing verified solution handle"
                )
            if self._imported_verified_handles:
                if self._imported_verified_backend != backend:
                    raise WorkloadContractError(
                        "imported previous_verified is bound to another backend"
                    )
            elif (
                self._last_verified_backend != backend
                or self._backend_session_id != backend
            ):
                raise WorkloadContractError(
                    "previous_verified is available only in the retained backend session"
                )
        if int(action.native_rhs_block_size or 0) > capability.max_native_rhs_block_size:
            raise WorkloadContractError(
                "native_rhs_block_size exceeds backend capability"
            )
        if (
            int(action.native_rhs_block_size or 0) > 1
            and not capability.supports_native_multi_rhs
        ):
            raise WorkloadContractError("backend does not support native RHS blocks")
        if not capability.supports_setup_reuse and (
            action.setup_operation != "build"
            or action.rhs_per_setup != 1
            or action.decision_mode != "count"
            or action.decision_rhs_count != 1
        ):
            raise WorkloadContractError(
                "this backend exposes only a fused legacy K=1 call"
            )

        fingerprint = self._setup_fingerprint(backend, validated)
        active = self._active_setup
        if action.setup_operation == "build" and active is not None:
            raise WorkloadContractError(
                "build requires no active setup; use rebuild to replace it"
            )
        if action.setup_operation == "rebuild" and active is None:
            raise WorkloadContractError("rebuild requires an active setup")
        if action.setup_operation == "reuse":
            if not capability.supports_setup_reuse:
                raise WorkloadContractError("backend does not support setup reuse")
            if active is None:
                raise WorkloadContractError("reuse requires an active setup")
            if (
                active.backend != backend
                or active.numerical_fingerprint_sha256 != fingerprint
                or active.rhs_per_setup != action.rhs_per_setup
                or active.remaining_rhs_attempts <= 0
            ):
                raise WorkloadContractError(
                    "reuse does not match the active setup fingerprint and lease"
                )

        if action.decision_mode == "until_eos":
            if self.descriptor.policy_mode != "one_shot":
                raise WorkloadContractError(
                    "until_eos is available only to a one-shot policy"
                )
            if (
                self.descriptor.arrival_mode != "stream"
                or self.descriptor.expose_total_rhs
            ):
                raise WorkloadContractError(
                    "until_eos requires a hidden-total stream workload"
                )
            if action.rhs_selector != "pending_in_order":
                raise WorkloadContractError(
                    "until_eos requires rhs_selector='pending_in_order'"
                )
            if action.setup_operation != "build":
                raise WorkloadContractError(
                    "until_eos must build its initial setup"
                )
        candidates = self._candidate_ordinals(action)
        count = (
            len(candidates)
            if action.decision_mode == "until_eos"
            else int(action.decision_rhs_count or 0)
        )
        if count > len(candidates):
            raise WorkloadContractError(
                "decision scope exceeds eligible RHSs under rhs_selector"
            )
        if self.descriptor.policy_mode == "one_shot" and action.decision_mode == "count":
            horizon_is_known = (
                self.descriptor.expose_total_rhs
                or self._end_of_stream_announced
            )
            if not horizon_is_known:
                raise WorkloadContractError(
                    "a hidden-total stream one-shot must use decision_scope until_eos"
                )
            if count != len(candidates) or len(candidates) != len(self._rhs):
                raise WorkloadContractError(
                    "the sole known-horizon one-shot execute action must cover all RHSs"
                )
        targets = candidates[:count]
        if action.setup_operation == "reuse":
            initial_capacity = int(active.remaining_rhs_attempts if active else 0)
            initial_exists = True
        else:
            initial_capacity = 0
            initial_exists = False
        hidden_until_eos = action.decision_mode == "until_eos"
        if hidden_until_eos:
            # The private horizon must not affect whether the only one-shot
            # action is accepted.  Reserve only the initial build that occurs
            # immediately; RHS/call/rebuild limits are enforced just before
            # each operation as the ordered stream becomes visible.
            setup_builds: int | None = 1
            native_calls: int | None = None
        else:
            setup_builds, native_calls = self._schedule_costs(
                rhs_count=count,
                rhs_per_setup=int(action.rhs_per_setup or 0),
                native_block_size=int(action.native_rhs_block_size or 0),
                initial_setup_capacity=initial_capacity,
                initial_setup_exists=initial_exists,
            )
        remaining = self._remaining_budget()
        requirements = {
            "actions": 1,
            "rhs_attempts": 0 if hidden_until_eos else count,
            "setup_builds": int(setup_builds or 0),
            "native_calls": 0 if native_calls is None else native_calls,
        }
        for name, required in requirements.items():
            if required > remaining[name]:
                raise WorkloadContractError(
                    f"action is unaffordable under remaining {name} budget"
                )
        return validated, fingerprint, targets, setup_builds, native_calls

    def submit_action(self, raw_action: Any) -> dict[str, Any]:
        if self._phase not in {SessionPhase.READY, SessionPhase.FEEDBACK_READY}:
            raise WorkloadSessionError(
                f"cannot submit an action while session phase is {self._phase.value}"
            )
        if self._proposal_used >= self.descriptor.budget.proposal_limit:
            raise WorkloadSessionError("proposal budget is exhausted")
        state_before = self._private_state()
        self._proposal_used += 1
        try:
            action = (
                parse_action_json(raw_action)
                if type(raw_action) is str
                else parse_action(raw_action)
            )
        except WorkloadContractError as exc:
            self._finish_if_no_future_proposal()
            return self._public_event(self._append_receipt(
                "proposal_rejected",
                {"failure_type": "malformed_action", "message": str(exc)},
                state_before=state_before,
            ))
        if action.kind == "stop":
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = (
                "policy_stopped_satisfied"
                if self.coverage_satisfied()
                else "policy_stopped_unsatisfied"
            )
            return self._public_event(self._append_receipt(
                "policy_stopped",
                {
                    "action": action.metadata(),
                    "coverage": self._public_coverage_value(),
                    "coverage_satisfied": self.coverage_satisfied(),
                    "private_coverage": self.coverage_value(),
                },
                state_before=state_before,
            ))
        try:
            configuration, fingerprint, targets, predicted_builds, predicted_calls = (
                self._validate_action(action)
            )
        except (WorkloadContractError, NativeSessionError) as exc:
            self._finish_if_no_future_proposal()
            return self._public_event(self._append_receipt(
                "proposal_rejected",
                {
                    "failure_type": "illegal_or_unaffordable_action",
                    "message": str(exc),
                    "action_sha256": action.action_sha256,
                },
                state_before=state_before,
            ))

        self._action_used += 1
        self._phase = SessionPhase.EXECUTING
        self._latest_action_receipt_ordinal = len(self._receipts)
        self._latest_action_public = {
            "backend": action.backend,
            "rhs_selector": action.rhs_selector,
            "decision_scope": dict(action.metadata()["decision_scope"]),
            "configuration": json.loads(canonical_json(configuration)),
            "lifecycle": dict(action.metadata()["lifecycle"]),
        }
        self._latest_action_outcome = "executing"
        self._latest_action_failure = None
        self._latest_action_cost_start = dict(self._cost)
        self._latest_action_worker_wall_start = (
            self._current_worker_action_wall_sec()
        )
        self._latest_action_time_delta = None
        self._current_action = _ActionProgress(
            action=action,
            action_configuration=configuration,
            setup_fingerprint_sha256=fingerprint,
            target_ordinals=targets,
            next_target_index=0,
            action_receipt_ordinal=self._latest_action_receipt_ordinal,
        )
        accepted_receipt = self._append_receipt(
            "action_accepted",
            {
                "action": action.metadata(),
                "action_sha256": action.action_sha256,
                "target_ordinals": list(targets),
                "predicted_setup_builds": predicted_builds,
                "predicted_native_calls": predicted_calls,
            },
            state_before=state_before,
        )
        switching_active_backend = (
            self._active_setup is not None
            and self._active_setup.backend != str(action.backend)
        )
        if switching_active_backend:
            before_switch = self._private_state()
            old_backend = self._active_setup.backend
            try:
                self._begin_native_action(old_backend)
                self._drop_active_setup(reason="backend_switch")
                self._end_native_action(suppress_errors=False)
            except NativeSessionError as exc:
                self._discard_backend_session()
                self._end_action_after_failure(
                    event_kind="setup_drop_failed",
                    failure=exc,
                    state_before=before_switch,
                )
                return self._public_event(self._last_receipt())
        before_boundary = self._private_state()
        try:
            self._begin_native_action(str(action.backend))
        except NativeSessionError as exc:
            self._discard_backend_session()
            self._end_action_after_failure(
                event_kind="action_boundary_failed",
                failure=exc,
                state_before=before_boundary,
            )
            return self._public_event(self._last_receipt())
        self._append_receipt(
            "action_boundary_started",
            {
                "action_timeout_sec": self.descriptor.budget.action_timeout_sec,
                "workload_deadline_remaining_sec": (
                    self._workload_deadline_remaining_sec()
                ),
            },
            state_before=before_boundary,
        )
        if action.setup_operation == "rebuild" and self._active_setup is not None:
            before_drop = self._private_state()
            try:
                self._drop_active_setup(reason="action_rebuild")
            except NativeSessionError as exc:
                self._discard_backend_session()
                self._end_action_after_failure(
                    event_kind="setup_drop_failed",
                    failure=exc,
                    state_before=before_drop,
                )
                return self._public_event(self._last_receipt())
        if action.setup_operation in {"build", "rebuild"}:
            if not self._build_current_setup():
                return self._public_event(self._last_receipt())
        self._drive_current_action()
        return self._public_event(
            self._last_receipt() if self._receipts else accepted_receipt
        )

    def _ensure_backend_session(self, backend: str) -> BackendSession:
        if self._backend_session_id == backend and self._backend_session is not None:
            return self._backend_session
        if self._backend_session is not None:
            self._backend_session.close()
            self._last_verified_handle = None
            self._last_verified_backend = None
        self._backend_session = self._factories[backend].open(self.descriptor)
        self._backend_session_id = backend
        if self._backend_session.capabilities.backend_id != backend:
            raise NativeSessionError(
                "backend session identity does not match its factory",
                stage="bind",
                failure_type="backend_identity_mismatch",
                infrastructure_failure=True,
            )
        return self._backend_session

    def _workload_deadline_remaining_sec(self) -> float | None:
        limit = self.descriptor.budget.workload_timeout_sec
        if limit is None:
            return None
        if self.descriptor.budget.deadline_scope == "end_to_end":
            elapsed = self._monotonic() - self._workload_wall_started
        else:
            elapsed = self._current_worker_action_wall_sec()
        return max(0.0, limit - elapsed)

    def _current_worker_action_wall_sec(self) -> float:
        elapsed = self._worker_action_wall_sec
        if self._action_hook_open and self._action_wall_started is not None:
            elapsed += max(0.0, self._monotonic() - self._action_wall_started)
        return elapsed

    def _action_timeout_remaining_sec(self) -> float | None:
        limit = self.descriptor.budget.action_timeout_sec
        if limit is None:
            return None
        current = self._current_action
        used = 0.0 if current is None else current.active_wall_sec
        if self._action_hook_open and self._action_wall_started is not None:
            used += max(0.0, self._monotonic() - self._action_wall_started)
        return max(0.0, limit - used)

    def _begin_native_action(self, backend: str) -> None:
        if self._action_hook_open:
            raise WorkloadSessionError("native action boundary is already open")
        # Opening a backend may serialize the matrix, start MPI/OpenMP, launch
        # a child, and load the operator.  That is real action work and must be
        # charged to the numerical-worker/action clocks rather than occurring
        # in an unmeasured gap before ``begin_action``.
        self._action_hook_open = True
        self._action_wall_started = self._monotonic()
        self._action_component_sec_at_start = sum(
            value
            for name, value in self._cost.items()
            if name != "unattributed_sec"
        )
        try:
            session = self._ensure_backend_session(backend)
            remaining = self._workload_deadline_remaining_sec()
            session.begin_action(
                action_timeout_sec=self._action_timeout_remaining_sec(),
                workload_deadline_remaining_sec=remaining,
            )
        except BaseException:
            self._end_native_action(suppress_errors=True)
            raise

    def _end_native_action(self, *, suppress_errors: bool) -> None:
        if not self._action_hook_open:
            return
        session = self._backend_session
        started = self._action_wall_started
        component_start = self._action_component_sec_at_start
        pending_error: NativeSessionError | None = None
        try:
            if session is None:
                pending_error = NativeSessionError(
                    "open action boundary has no backend session",
                    stage="action_boundary",
                    failure_type="session_state_error",
                    infrastructure_failure=True,
                )
            else:
                session.end_action()
        except NativeSessionError as exc:
            pending_error = exc
        finally:
            if started is not None:
                elapsed = max(0.0, self._monotonic() - started)
                self._worker_action_wall_sec += elapsed
                if self._current_action is not None:
                    self._current_action.active_wall_sec += elapsed
                component_end = sum(
                    value
                    for name, value in self._cost.items()
                    if name != "unattributed_sec"
                )
                component_delta = max(
                    0.0,
                    component_end
                    - (component_start if component_start is not None else component_end),
                )
                self._cost["unattributed_sec"] += max(
                    0.0, elapsed - component_delta
                )
            self._action_hook_open = False
            self._action_wall_started = None
            self._action_component_sec_at_start = None
        if pending_error is not None and not suppress_errors:
            raise pending_error

    def _pause_for_rhs(self) -> None:
        current = self._current_action
        if current is None:
            raise WorkloadSessionError("cannot pause without a current action")
        self._end_native_action(suppress_errors=False)
        current.idle_started_monotonic = self._monotonic()

    def _resume_after_rhs_wait(self) -> None:
        current = self._current_action
        if current is None:
            raise WorkloadSessionError("cannot resume without a current action")
        if current.idle_started_monotonic is not None:
            self._retained_idle_sec += max(
                0.0, self._monotonic() - current.idle_started_monotonic
            )
            current.idle_started_monotonic = None
        self._begin_native_action(str(current.action.backend))

    def _finish_retained_idle(self) -> None:
        current = self._current_action
        if current is None or current.idle_started_monotonic is None:
            return
        self._retained_idle_sec += max(
            0.0, self._monotonic() - current.idle_started_monotonic
        )
        current.idle_started_monotonic = None

    def _current_retained_idle_sec(self) -> float:
        current = self._current_action
        live = self._retained_idle_sec
        if current is not None and current.idle_started_monotonic is not None:
            live += max(0.0, self._monotonic() - current.idle_started_monotonic)
        return live

    def _drop_active_setup(self, *, reason: str, record: bool = True) -> None:
        if self._active_setup is None:
            return
        if self._backend_session is None:
            raise WorkloadSessionError("active setup has no backend session")
        before = self._private_state()
        active = self._active_setup
        self._backend_session.drop_setup()
        self._active_setup = None
        if record:
            self._append_receipt(
                "setup_dropped",
                {
                    "backend": active.backend,
                    "setup_id": active.setup_id,
                    "reason": reason,
                    "used_rhs_attempts": active.used_rhs_attempts,
                    "rhs_per_setup": active.rhs_per_setup,
                },
                state_before=before,
            )

    def _discard_backend_session(self) -> None:
        """Invalidate a native session after a typed backend/protocol failure."""

        session = self._backend_session
        self._end_native_action(suppress_errors=True)
        self._active_setup = None
        self._backend_session = None
        self._backend_session_id = None
        self._last_verified_handle = None
        self._last_verified_backend = None
        if session is None:
            return
        try:
            session.close()
        except NativeSessionError:
            # The original typed failure remains authoritative.  A subsequent
            # action will open a fresh backend session instead of reusing
            # potentially corrupted native state.
            pass

    def _record_peak(
        self, peak: int | None, provenance: Mapping[str, Any]
    ) -> None:
        if peak is None:
            pass
        else:
            # The typed result field remains a backend-native getrusage RSS
            # diagnostic.  It is never promoted into the workload memory
            # contract, whose metric may instead be cgroup memory charge.
            self._backend_native_peak_rss_bytes = (
                int(peak)
                if self._backend_native_peak_rss_bytes is None
                else max(self._backend_native_peak_rss_bytes, int(peak))
            )
        evidence = provenance.get("resource_evidence")
        if evidence is None:
            return
        if not isinstance(evidence, Mapping) or set(evidence) != _RESOURCE_EVIDENCE_KEYS:
            raise WorkloadSessionError(
                "backend resource_evidence has an unexpected schema"
            )
        self._ingest_resource_evidence(dict(evidence), strict_scope=False)

    def _ingest_resource_evidence(
        self, evidence: Mapping[str, Any], *, strict_scope: bool
    ) -> None:
        if set(evidence) != _RESOURCE_EVIDENCE_KEYS:
            raise WorkloadSessionError("resource evidence has an unexpected schema")
        current = evidence["current_bytes"]
        peak = evidence["peak_bytes"]
        tasks = evidence["task_count"]
        for name, value in (
            ("current_bytes", current),
            ("peak_bytes", peak),
            ("task_count", tasks),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise WorkloadSessionError(
                    f"resource evidence {name} must be a nonnegative integer"
                )
        if peak < current:
            raise WorkloadSessionError(
                "resource evidence peak_bytes is below current_bytes"
            )
        elapsed_values: dict[str, float] = {}
        for name in ("elapsed_wall_sec", "workload_accounted_sec"):
            raw = evidence[name]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise WorkloadSessionError(
                    f"resource evidence {name} must be numeric"
                )
            value = float(raw)
            if not math.isfinite(value) or value < 0.0:
                raise WorkloadSessionError(
                    f"resource evidence {name} must be finite and nonnegative"
                )
            elapsed_values[name] = value
        if elapsed_values["workload_accounted_sec"] > elapsed_values["elapsed_wall_sec"] + 1.0e-9:
            raise WorkloadSessionError(
                "resource workload-accounted time exceeds elapsed wall time"
            )
        scope = evidence["scope"]
        if scope not in {"native_process_tree", "trusted_workload_tree"}:
            raise WorkloadSessionError("resource evidence scope is unsupported")
        if scope != self.descriptor.budget.rss_scope:
            if strict_scope:
                raise WorkloadSessionError(
                    "resource evidence scope does not match the frozen workload budget"
                )
            return
        formal = evidence["formal"]
        method = evidence["method"]
        metric_kind = evidence["metric_kind"]
        if type(formal) is not bool:
            raise WorkloadSessionError("resource evidence formal must be boolean")
        if type(method) is not str or not method:
            raise WorkloadSessionError("resource evidence method must be nonempty")
        if metric_kind not in {
            _FORMAL_MEMORY_METRIC,
            "linux_process_group_rss_polling",
            "linux_getrusage_self_peak_rss",
            "darwin_process_group_rss_polling",
            "darwin_getrusage_self_peak_rss",
        }:
            raise WorkloadSessionError("resource evidence metric_kind is unsupported")
        if formal and metric_kind != _FORMAL_MEMORY_METRIC:
            raise WorkloadSessionError(
                "formal resource evidence must use cgroup v2 memory charge"
            )
        if self._memory_metric_kind is not None and metric_kind != self._memory_metric_kind:
            raise WorkloadSessionError(
                "resource evidence changed memory metric inside one workload"
            )
        self._memory_metric_kind = str(metric_kind)
        self._current_memory_bytes = int(current)
        self._peak_memory_bytes = (
            int(peak)
            if self._peak_memory_bytes is None
            else max(self._peak_memory_bytes, int(peak))
        )
        self._resource_task_count = int(tasks)
        self._resource_elapsed_wall_sec = max(
            self._resource_elapsed_wall_sec or 0.0,
            elapsed_values["elapsed_wall_sec"],
        )
        self._resource_workload_accounted_sec = max(
            self._resource_workload_accounted_sec or 0.0,
            elapsed_values["workload_accounted_sec"],
        )
        self._peak_memory_all_formal = (
            formal
            if self._peak_memory_all_formal is None
            else self._peak_memory_all_formal and formal
        )
        self._memory_evidence_methods.add(str(method))

    def record_resource_evidence(
        self,
        *,
        current_bytes: int,
        peak_bytes: int,
        task_count: int,
        elapsed_wall_sec: float,
        workload_accounted_sec: float,
        scope: str,
        formal: bool,
        method: str,
        metric_kind: str,
    ) -> dict[str, Any]:
        """Controller-only ingestion for an outer cgroup/workload monitor."""

        if self._receipts and self._receipts[-1]["event_kind"] == "session_closed":
            raise WorkloadSessionError("cannot record resources after session close")
        before = self._private_state()
        evidence = {
            "current_bytes": current_bytes,
            "peak_bytes": peak_bytes,
            "task_count": task_count,
            "elapsed_wall_sec": elapsed_wall_sec,
            "workload_accounted_sec": workload_accounted_sec,
            "scope": scope,
            "formal": formal,
            "method": method,
            "metric_kind": metric_kind,
        }
        self._ingest_resource_evidence(evidence, strict_scope=True)
        receipt = self._append_receipt(
            "resource_evidence_recorded",
            evidence,
            state_before=before,
        )
        resource_reason = self._terminal_resource_reason()
        if resource_reason is not None:
            self._terminate_resource(resource_reason)
            return self._public_event(self._last_receipt())
        return self._public_event(receipt)

    def _build_current_setup(self) -> bool:
        current = self._current_action
        if current is None:
            raise WorkloadSessionError("there is no current action")
        action = current.action
        if self._setup_build_used >= self.descriptor.budget.setup_build_limit:
            self._terminate_budget("setup_build_budget_exhausted")
            return False
        before = self._private_state()
        self._setup_build_used += 1
        try:
            session = self._ensure_backend_session(str(action.backend))
            result = session.build_setup(
                current.action_configuration,
                setup_fingerprint_sha256=current.setup_fingerprint_sha256,
            )
            if canonical_sha256(dict(result.effective_configuration)) != canonical_sha256(
                current.action_configuration
            ):
                raise NativeSessionError(
                    "native effective configuration differs from the canonical action",
                    stage="setup",
                    failure_type="effective_state_mismatch",
                    infrastructure_failure=True,
                )
        except (NativeSessionError, WorkloadContractError) as raw_exc:
            exc = (
                raw_exc
                if isinstance(raw_exc, NativeSessionError)
                else NativeSessionError(
                    "native setup returned an invalid typed result",
                    stage="protocol",
                    failure_type="native_protocol_mismatch",
                    infrastructure_failure=True,
                )
            )
            self._discard_backend_session()
            self._end_action_after_failure(
                event_kind="setup_failed",
                failure=exc,
                state_before=before,
            )
            return False
        self._cost["setup_sec"] += result.setup_time_sec
        self._record_peak(result.peak_rss_bytes, result.provenance)
        self._active_setup = _ActiveSetup(
            backend=str(action.backend),
            numerical_fingerprint_sha256=current.setup_fingerprint_sha256,
            setup_id=result.setup_id,
            setup_receipt_ordinal=len(self._receipts),
            configuration=dict(current.action_configuration),
            rhs_per_setup=int(action.rhs_per_setup or 0),
            used_rhs_attempts=0,
        )
        self._append_receipt(
            "setup_built",
            {
                "backend": action.backend,
                "setup_id": result.setup_id,
                "setup_fingerprint_sha256": current.setup_fingerprint_sha256,
                "setup_time_sec": result.setup_time_sec,
                "peak_rss_bytes": result.peak_rss_bytes,
                "effective_configuration": dict(result.effective_configuration),
                "provenance": dict(result.provenance),
            },
            state_before=before,
        )
        resource_reason = self._terminal_resource_reason()
        if resource_reason is not None:
            self._terminate_resource(resource_reason)
            return False
        return True

    def _end_action_after_failure(
        self,
        *,
        event_kind: str,
        failure: NativeSessionError,
        state_before: Mapping[str, Any],
    ) -> None:
        self._finish_retained_idle()
        self._end_native_action(suppress_errors=True)
        self._latest_action_outcome = "failed"
        self._latest_action_failure = {
            "stage": failure.stage,
            "failure_type": failure.failure_type,
            "infrastructure_failure": failure.infrastructure_failure,
        }
        self._freeze_latest_action_time_delta()
        self._current_action = None
        if failure.infrastructure_failure:
            # A broken protocol, build identity, process launch, or trusted
            # verification boundary is not a numerical outcome that another
            # agent proposal may safely retry.  End this workload instead of
            # silently opening a fresh child under the same experimental arm.
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "infrastructure_failure"
            self._latest_action_outcome = "infrastructure_terminated"
        self._append_receipt(
            event_kind,
            {
                "stage": failure.stage,
                "failure_type": failure.failure_type,
                "infrastructure_failure": failure.infrastructure_failure,
                "process_exitcode": failure.process_exitcode,
                "message": str(failure),
            },
            state_before=state_before,
        )
        resource_reason = self._native_resource_failure_reason(failure.failure_type)
        if resource_reason is not None:
            self._terminate_resource(resource_reason)
        elif failure.infrastructure_failure:
            return
        else:
            self._finish_if_no_future_proposal()

    def _terminate_resource(self, reason: str) -> None:
        before = self._private_state()
        self._finish_retained_idle()
        self._end_native_action(suppress_errors=True)
        self._phase = SessionPhase.TERMINAL
        self._terminal_reason = reason
        if self._latest_action_receipt_ordinal is not None:
            self._latest_action_outcome = "resource_terminated"
            self._latest_action_failure = {
                "stage": "resource_guard",
                "failure_type": reason,
                "infrastructure_failure": False,
            }
        self._freeze_latest_action_time_delta()
        self._current_action = None
        try:
            self._drop_active_setup(reason="resource_limit", record=False)
        except (NativeSessionError, WorkloadSessionError):
            self._active_setup = None
        self._append_receipt(
            "resource_limit_exceeded",
            {
                "failure_type": reason,
                "peak_memory_bytes": self._peak_memory_bytes,
                "memory_metric_kind": self._memory_metric_kind,
                "numerical_accounted_sec": self.numerical_accounted_sec,
            },
            state_before=before,
        )

    def _terminate_budget(self, reason: str) -> None:
        """Stop before an operation that would exceed a public count budget.

        Known-horizon actions reserve their whole cost during validation.  A
        hidden ``until_eos`` action cannot do that without leaking the private
        horizon, so the same limits are enforced operation by operation here.
        Counters are never incremented beyond their declared limits.
        """

        before = self._private_state()
        self._finish_retained_idle()
        try:
            self._end_native_action(suppress_errors=False)
        except NativeSessionError as exc:
            self._discard_backend_session()
            self._end_action_after_failure(
                event_kind="action_boundary_failed",
                failure=exc,
                state_before=before,
            )
            return
        completed = (
            0
            if self._current_action is None
            else self._current_action.next_target_index
        )
        self._latest_action_outcome = "budget_exhausted"
        self._latest_action_failure = {
            "stage": "trusted_budget",
            "failure_type": reason,
            "infrastructure_failure": False,
        }
        self._freeze_latest_action_time_delta()
        self._current_action = None
        self._phase = SessionPhase.TERMINAL
        self._terminal_reason = reason
        self._append_receipt(
            "budget_exhausted",
            {
                "failure_type": reason,
                "completed_in_group": completed,
            },
            state_before=before,
        )

    def _target_visible(self, ordinal: int) -> bool:
        return self._rhs[ordinal].visible

    def _initial_guess_handles(
        self, ordinals: tuple[int, ...], mode: str
    ) -> tuple[VerifiedSolutionHandle | None, ...]:
        if mode in {"zero", "not_applicable"}:
            return tuple(None for _ in ordinals)
        if mode == "previous_verified_else_zero":
            if len(ordinals) != 1:
                raise WorkloadSessionError(
                    "verified warm-start fallback requires scalar RHS application"
                )
            handle = self._last_verified_handle
            if handle is None:
                return (None,)
            if (
                handle.operator_sha256 != self.descriptor.operator_sha256
                or handle.coordinate_system_sha256
                != self.descriptor.coordinate_system_sha256
            ):
                raise WorkloadSessionError("previous verified handle is incompatible")
            return (handle,)
        if mode != "previous_verified":
            raise WorkloadSessionError(f"unsupported trusted initial guess mode {mode!r}")
        if len(ordinals) != 1:
            raise WorkloadSessionError("previous_verified handle state drifted")
        if self._imported_verified_backend is not None:
            handle = self._imported_verified_handles.get(ordinals[0])
        else:
            handle = self._last_verified_handle
        if handle is None:
            raise WorkloadSessionError("previous_verified handle state drifted")
        operator_compatible = handle.operator_sha256 in {
            self.descriptor.operator_sha256,
            self._q_prior_operator_sha256,
        }
        if (
            not operator_compatible
            or handle.coordinate_system_sha256
            != self.descriptor.coordinate_system_sha256
        ):
            raise WorkloadSessionError("previous verified handle is incompatible")
        return (handle,)

    def _drive_current_action(self) -> None:
        while self._current_action is not None and self._phase != SessionPhase.TERMINAL:
            current = self._current_action
            if current.next_target_index >= len(current.target_ordinals):
                if (
                    current.action.decision_mode == "until_eos"
                    and not self._end_of_stream_announced
                ):
                    before = self._private_state()
                    try:
                        self._pause_for_rhs()
                    except NativeSessionError as exc:
                        self._discard_backend_session()
                        self._end_action_after_failure(
                            event_kind="action_boundary_failed",
                            failure=exc,
                            state_before=before,
                        )
                        return
                    self._phase = SessionPhase.WAITING_FOR_RHS
                    self._latest_action_outcome = "waiting_for_rhs"
                    self._append_receipt(
                        "action_waiting_for_rhs",
                        {
                            "completed_in_group": current.next_target_index,
                            "decision_scope": current.action.metadata()[
                                "decision_scope"
                            ],
                        },
                        state_before=before,
                    )
                    return
                if self._phase == SessionPhase.WAITING_FOR_RHS:
                    self._finish_retained_idle()
                self._complete_current_group()
                return
            next_ordinal = current.target_ordinals[current.next_target_index]
            if not self._target_visible(next_ordinal):
                before = self._private_state()
                try:
                    self._pause_for_rhs()
                except NativeSessionError as exc:
                    self._discard_backend_session()
                    self._end_action_after_failure(
                        event_kind="action_boundary_failed",
                        failure=exc,
                        state_before=before,
                    )
                    return
                self._phase = SessionPhase.WAITING_FOR_RHS
                self._latest_action_outcome = "waiting_for_rhs"
                self._append_receipt(
                    "action_waiting_for_rhs",
                    {
                        "completed_in_group": current.next_target_index,
                        "decision_scope": current.action.metadata()["decision_scope"],
                    },
                    state_before=before,
                )
                return
            if self._phase == SessionPhase.WAITING_FOR_RHS:
                before_resume = self._private_state()
                try:
                    self._resume_after_rhs_wait()
                except NativeSessionError as exc:
                    self._discard_backend_session()
                    self._end_action_after_failure(
                        event_kind="action_boundary_failed",
                        failure=exc,
                        state_before=before_resume,
                    )
                    return
                self._phase = SessionPhase.EXECUTING
                self._latest_action_outcome = "executing"
                self._append_receipt(
                    "action_resumed",
                    {
                        "completed_in_group": current.next_target_index,
                        "decision_scope": current.action.metadata()[
                            "decision_scope"
                        ],
                    },
                    state_before=before_resume,
                )
            else:
                self._phase = SessionPhase.EXECUTING
            if self._active_setup is None:
                if not self._build_current_setup():
                    return
            active = self._active_setup
            if active is None:
                return
            if active.remaining_rhs_attempts <= 0:
                before_drop = self._private_state()
                try:
                    self._drop_active_setup(reason="setup_lease_exhausted")
                except NativeSessionError as exc:
                    self._discard_backend_session()
                    self._end_action_after_failure(
                        event_kind="setup_drop_failed",
                        failure=exc,
                        state_before=before_drop,
                    )
                    return
                continue
            hidden_horizon_before_eos = (
                current.action.decision_mode == "until_eos"
                and not self._end_of_stream_announced
            )
            public_block_boundary = min(
                int(current.action.native_rhs_block_size or 0),
                active.remaining_rhs_attempts,
            )
            if hidden_horizon_before_eos:
                # Do not shorten this target with the private workload
                # remainder.  Given the same disclosed prefix, K=1 and K=2
                # must both wait for q visible eligible RHSs.  Only an
                # explicit EOS may authorize a final partial native block.
                max_block = public_block_boundary
                visible_target_count = max(
                    0,
                    sum(state.visible for state in self._rhs)
                    - current.next_target_index,
                )
                available_in_next_block = min(max_block, visible_target_count)
                block = list(
                    current.target_ordinals[
                        current.next_target_index : current.next_target_index
                        + available_in_next_block
                    ]
                )
            else:
                max_block = min(
                    public_block_boundary,
                    len(current.target_ordinals) - current.next_target_index,
                )
                block = []
                for offset in range(max_block):
                    ordinal = current.target_ordinals[
                        current.next_target_index + offset
                    ]
                    if not self._target_visible(ordinal):
                        break
                    block.append(ordinal)
            # A native block size is a real batching decision, not merely an
            # upper bound.  In a stream, retain the action and wait until the
            # declared block (or the final/setup-boundary partial block) is
            # available instead of silently degrading q=10 into ten q=1 calls.
            if len(block) < max_block:
                before = self._private_state()
                try:
                    self._pause_for_rhs()
                except NativeSessionError as exc:
                    self._discard_backend_session()
                    self._end_action_after_failure(
                        event_kind="action_boundary_failed",
                        failure=exc,
                        state_before=before,
                    )
                    return
                self._phase = SessionPhase.WAITING_FOR_RHS
                self._latest_action_outcome = "waiting_for_rhs"
                self._append_receipt(
                    "action_waiting_for_rhs",
                    {
                        "completed_in_group": current.next_target_index,
                        "decision_scope": current.action.metadata()["decision_scope"],
                        "native_block_size": max_block,
                        "available_in_next_block": len(block),
                    },
                    state_before=before,
                )
                return
            if not block:
                continue
            ordinals = tuple(block)
            remaining_budget = self._remaining_budget()
            if len(ordinals) > remaining_budget["rhs_attempts"]:
                self._terminate_budget("rhs_attempt_budget_exhausted")
                return
            if remaining_budget["native_calls"] <= 0:
                self._terminate_budget("native_call_budget_exhausted")
                return
            guesses = self._initial_guess_handles(
                ordinals, str(current.action.initial_guess)
            )
            before = self._private_state()
            self._rhs_attempt_used += len(ordinals)
            self._native_call_used += 1
            active.used_rhs_attempts += len(ordinals)
            for ordinal in ordinals:
                self._rhs[ordinal].attempt_count += 1
            try:
                if self._backend_session is None:
                    raise NativeSessionError(
                        "active setup has no backend session",
                        stage="solve",
                        failure_type="session_state_error",
                        infrastructure_failure=True,
                    )
                result = self._backend_session.solve_block(
                    ordinals, initial_guess_handles=guesses
                )
                observed = tuple(item.rhs_ordinal for item in result.rhs_results)
                if observed != ordinals or result.native_call_count != 1:
                    raise NativeSessionError(
                        "native block result does not match its request",
                        stage="protocol",
                        failure_type="native_protocol_mismatch",
                        infrastructure_failure=True,
                    )
                for item in result.rhs_results:
                    if not isinstance(item, RHSResult):
                        raise NativeSessionError(
                            "native block returned an untyped RHS result",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
                    evidence_values = (
                        item.true_residual_norm,
                        item.rhs_scale_norm,
                        item.true_relative_residual,
                        item.target_residual_norm,
                        item.quality_ratio,
                    )
                    if all(value is None for value in evidence_values):
                        if (
                            item.verified_converged
                            or item.status == "success"
                            or item.solution_handle is not None
                        ):
                            raise NativeSessionError(
                                "native RHS result without evidence claims success",
                                stage="protocol",
                                failure_type="native_protocol_mismatch",
                                infrastructure_failure=True,
                            )
                        continue
                    if any(value is None for value in evidence_values):
                        raise NativeSessionError(
                            "native RHS acceptance evidence is incomplete",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
                    scale = max(
                        self.descriptor.rhs_l2_norms[item.rhs_ordinal],
                        self.descriptor.rhs_near_zero_threshold,
                    )
                    target = max(
                        self.descriptor.target_atol,
                        self.descriptor.target_rtol * scale,
                    )
                    residual = float(item.true_residual_norm)
                    relative = float(item.true_relative_residual)
                    quality = float(item.quality_ratio)
                    if (
                        not math.isclose(
                            float(item.rhs_scale_norm),
                            scale,
                            rel_tol=1e-12,
                            abs_tol=1e-15,
                        )
                        or not math.isclose(
                            float(item.target_residual_norm),
                            target,
                            rel_tol=1e-12,
                            abs_tol=1e-15,
                        )
                        or not math.isclose(
                            relative,
                            residual / scale,
                            rel_tol=1e-12,
                            abs_tol=1e-15,
                        )
                        or not math.isclose(
                            quality,
                            residual / target,
                            rel_tol=1e-12,
                            abs_tol=1e-15,
                        )
                        or item.verified_converged != (
                            quality <= 1.0
                            and item.diagnostics.get("native_verified") is not False
                        )
                        or (item.status == "success") != item.verified_converged
                    ):
                        raise NativeSessionError(
                            "native RHS acceptance evidence disagrees with the workload contract",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
                    handle = item.solution_handle
                    if (
                        item.verified_converged
                        and (
                            handle is None
                            or handle.rhs_ordinal != item.rhs_ordinal
                            or handle.operator_sha256
                            != self.descriptor.operator_sha256
                            or handle.coordinate_system_sha256
                            != self.descriptor.coordinate_system_sha256
                        )
                    ) or (not item.verified_converged and handle is not None):
                        raise NativeSessionError(
                            "native block returned an incompatible verified handle",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
            except (NativeSessionError, WorkloadContractError) as raw_exc:
                exc = (
                    raw_exc
                    if isinstance(raw_exc, NativeSessionError)
                    else NativeSessionError(
                        "native solve returned invalid typed evidence",
                        stage="protocol",
                        failure_type="native_protocol_mismatch",
                        infrastructure_failure=True,
                    )
                )
                failure_receipt_ordinal = len(self._receipts)
                for ordinal in ordinals:
                    state = self._rhs[ordinal]
                    state.last_status = exc.failure_type
                    state.last_relative_residual = None
                    state.last_true_residual_norm = None
                    state.last_target_residual_norm = None
                    state.last_quality_ratio = None
                    state.last_iterations = None
                    state.last_block_receipt_ordinal = failure_receipt_ordinal
                    state.last_setup_receipt_ordinal = active.setup_receipt_ordinal
                    state.last_action_receipt_ordinal = (
                        current.action_receipt_ordinal
                    )
                self._discard_backend_session()
                self._end_action_after_failure(
                    event_kind="native_block_failed",
                    failure=exc,
                    state_before=before,
                )
                return
            self._cost["preprocess_sec"] += result.preprocess_time_sec
            self._cost["setup_sec"] += result.embedded_setup_time_sec
            self._cost["solve_sec"] += result.solve_time_sec
            self._cost["verify_sec"] += result.verify_time_sec
            self._cost["transfer_sec"] += result.transfer_time_sec
            self._record_peak(result.peak_rss_bytes, result.provenance)
            block_receipt_ordinal = len(self._receipts)
            for item in result.rhs_results:
                state = self._rhs[item.rhs_ordinal]
                state.last_status = item.status
                state.last_relative_residual = item.true_relative_residual
                state.last_true_residual_norm = item.true_residual_norm
                state.last_target_residual_norm = item.target_residual_norm
                state.last_quality_ratio = item.quality_ratio
                state.last_iterations = item.iterations
                state.last_block_receipt_ordinal = block_receipt_ordinal
                state.last_setup_receipt_ordinal = active.setup_receipt_ordinal
                state.last_action_receipt_ordinal = current.action_receipt_ordinal
                if item.verified_converged:
                    handle = item.solution_handle
                    if handle is None:
                        raise NativeSessionError(
                            "native verified result is missing its solution handle",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
                    if (
                        item.private_solution_values is not None
                        and item.private_solution_values.shape
                        != (self.descriptor.public_problem["n"],)
                    ):
                        raise NativeSessionError(
                            "native verified solution has an incompatible dimension",
                            stage="protocol",
                            failure_type="native_protocol_mismatch",
                            infrastructure_failure=True,
                        )
                    state.accepted = True
                    state.solution_handle = handle
                    state.private_solution_values = item.private_solution_values
                    self._imported_verified_handles.pop(item.rhs_ordinal, None)
                    self._last_verified_handle = handle
                    self._last_verified_backend = str(current.action.backend)
            current.next_target_index += len(ordinals)
            self._public_blocks.append(
                {
                    "block_receipt_ordinal": block_receipt_ordinal,
                    "setup_receipt_ordinal": active.setup_receipt_ordinal,
                    "action_receipt_ordinal": current.action_receipt_ordinal,
                    "rhs_ordinals": list(ordinals),
                    "time": {
                        "preprocess_sec": result.preprocess_time_sec,
                        "embedded_setup_sec": result.embedded_setup_time_sec,
                        "solve_sec": result.solve_time_sec,
                        "verify_sec": result.verify_time_sec,
                        "transfer_sec": result.transfer_time_sec,
                    },
                    "native_process_peak_rss_bytes": result.peak_rss_bytes,
                }
            )
            self._append_receipt(
                "native_block_completed",
                {
                    "action_sha256": current.action.action_sha256,
                    "setup_id": active.setup_id,
                    "rhs_ordinals": list(ordinals),
                    "initial_guess_handle_ids": [
                        None if handle is None else handle.handle_id for handle in guesses
                    ],
                    "block_result": result.receipt_metadata(),
                },
                state_before=before,
            )
            resource_reason = self._terminal_resource_reason()
            if resource_reason is not None:
                self._terminate_resource(resource_reason)
                return
            if (
                active.remaining_rhs_attempts == 0
                and not self._enable_q_cross_matrix_reuse
            ):
                before_drop = self._private_state()
                try:
                    self._drop_active_setup(reason="setup_lease_exhausted")
                except NativeSessionError as exc:
                    self._discard_backend_session()
                    self._end_action_after_failure(
                        event_kind="setup_drop_failed",
                        failure=exc,
                        state_before=before_drop,
                    )
                    return

    def _complete_current_group(self) -> None:
        current = self._current_action
        if current is None:
            raise WorkloadSessionError("there is no group to complete")
        before = self._private_state()
        targets = current.target_ordinals
        action_sha = current.action.action_sha256
        accepted_count = sum(self._rhs[index].accepted for index in targets)
        try:
            self._end_native_action(suppress_errors=False)
        except NativeSessionError as exc:
            self._discard_backend_session()
            self._end_action_after_failure(
                event_kind="action_boundary_failed",
                failure=exc,
                state_before=before,
            )
            return
        self._freeze_latest_action_time_delta()
        self._current_action = None
        self._latest_action_outcome = "completed"
        self._latest_action_failure = None
        self._finish_if_no_future_proposal()
        self._append_receipt(
            "group_completed",
            {
                "action_sha256": action_sha,
                "rhs_ordinals": list(targets),
                "attempted_count": len(targets),
                "accepted_count": accepted_count,
                "coverage": self._public_coverage_value(),
                "coverage_satisfied": self.coverage_satisfied(),
                "private_coverage": self.coverage_value(),
            },
            state_before=before,
        )

    def release_rhs(self, count: int = 1) -> dict[str, Any]:
        """Make the next stream RHSs visible and resume a waiting action."""

        if self.descriptor.arrival_mode != "stream":
            raise WorkloadSessionError("release_rhs is valid only for stream workloads")
        if self._phase == SessionPhase.TERMINAL:
            raise WorkloadSessionError("cannot release RHSs after session termination")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise WorkloadSessionError("release count must be a positive integer")
        invisible = [index for index, state in enumerate(self._rhs) if not state.visible]
        if count > len(invisible):
            raise WorkloadSessionError("release count exceeds remaining stream RHSs")
        before = self._private_state()
        released = invisible[:count]
        for ordinal in released:
            self._rhs[ordinal].visible = True
        if (
            self.descriptor.expose_total_rhs
            and all(state.visible for state in self._rhs)
        ):
            self._end_of_stream_announced = True
        receipt = self._append_receipt(
            "rhs_released",
            {
                "rhs_ordinals": released,
                "available_rhs": sum(state.visible for state in self._rhs),
                "end_of_stream": self._end_of_stream_announced,
            },
            state_before=before,
        )
        resource_reason = self._terminal_resource_reason()
        if resource_reason is not None:
            self._terminate_resource(resource_reason)
            return self._public_event(self._last_receipt())
        if self._current_action is not None:
            self._drive_current_action()
            return self._public_event(self._last_receipt())
        return self._public_event(receipt)

    def end_of_stream(self) -> dict[str, Any]:
        """Release the final trusted prefix and explicitly announce stream EOS."""

        if self.descriptor.arrival_mode != "stream":
            raise WorkloadSessionError("end_of_stream requires a stream workload")
        if self._phase == SessionPhase.TERMINAL:
            raise WorkloadSessionError("cannot announce EOS after session termination")
        if self._end_of_stream_announced:
            raise WorkloadSessionError("end of stream was already announced")
        before = self._private_state()
        released = [
            index for index, state in enumerate(self._rhs) if not state.visible
        ]
        for ordinal in released:
            self._rhs[ordinal].visible = True
        self._end_of_stream_announced = True
        current = self._current_action
        if (
            current is not None
            and self._phase == SessionPhase.WAITING_FOR_RHS
            and current.next_target_index >= len(current.target_ordinals)
        ):
            # Account retained idle inside this receipt's state transition;
            # otherwise EOS completion would mutate the receipt chain between
            # the EOS and group-completed records.
            self._finish_retained_idle()
        receipt = self._append_receipt(
            "end_of_stream_announced",
            {
                "rhs_ordinals": released,
                "available_rhs": len(self._rhs),
                "end_of_stream": True,
            },
            state_before=before,
        )
        resource_reason = self._terminal_resource_reason()
        if resource_reason is not None:
            self._terminate_resource(resource_reason)
            return self._public_event(self._last_receipt())
        if self._current_action is not None:
            self._drive_current_action()
            return self._public_event(self._last_receipt())
        self._finish_if_no_future_proposal()
        return self._public_event(self._last_receipt() if self._receipts else receipt)

    def result(self) -> dict[str, Any]:
        """Return public, per-RHS evidence with shared costs kept per block."""

        visible_states = [
            (ordinal, state)
            for ordinal, state in enumerate(self._rhs)
            if state.visible
        ]
        end_of_stream = self._end_of_stream_announced
        total_is_public = self.descriptor.expose_total_rhs or end_of_stream
        coverage = self.coverage_value() if total_is_public else None
        memory_limit = self.descriptor.budget.rss_limit_bytes
        memory_evidence_available = self._peak_memory_bytes is not None
        memory_within_limit = (
            True
            if memory_limit is None
            else (
                self._peak_memory_bytes is not None
                and self._peak_memory_bytes <= memory_limit
            )
        )
        memory_formally_verified = (
            True
            if memory_limit is None
            else (
                self._peak_memory_all_formal is True
                and self._memory_metric_kind == _FORMAL_MEMORY_METRIC
            )
        )
        live_resource_reason = self._terminal_resource_reason()
        resource_contract_satisfied = (
            memory_within_limit
            and memory_formally_verified
            and live_resource_reason is None
            and not (
                self._terminal_reason is not None
                and (
                    "memory_limit_exceeded" in self._terminal_reason
                    or "timeout_exceeded" in self._terminal_reason
                    or self._terminal_reason.startswith("resource_")
                )
            )
        )
        numerical_coverage_satisfied = (
            self.coverage_satisfied() if total_is_public else None
        )
        trusted_execution_satisfied = self._terminal_reason not in {
            "infrastructure_failure",
            "closed_by_controller",
        }
        contract_satisfied = (
            self._phase == SessionPhase.TERMINAL
            and numerical_coverage_satisfied is True
            and resource_contract_satisfied
            and trusted_execution_satisfied
        )
        return {
            "schema_version": "autopcg-workload-result-v1",
            "phase": self._phase.value,
            "terminal_reason": self._terminal_reason,
            "coverage": coverage,
            "coverage_threshold": self.descriptor.coverage.threshold,
            "coverage_satisfied": numerical_coverage_satisfied,
            "trusted_execution_satisfied": trusted_execution_satisfied,
            "contract_satisfied": contract_satisfied,
            "rhs_count": len(self._rhs) if total_is_public else None,
            "visible_rhs_count": len(visible_states),
            "end_of_stream": end_of_stream,
            "accepted_rhs_count": sum(state.accepted for _, state in visible_states),
            "attempted_rhs_count": sum(
                state.attempt_count > 0 for _, state in visible_states
            ),
            "rhs_results": [
                {
                    "ordinal": ordinal,
                    "status": state.last_status or "not_attempted",
                    "attempt_count": state.attempt_count,
                    "accepted": state.accepted,
                    "true_relative_residual": state.last_relative_residual,
                    "true_residual_norm": state.last_true_residual_norm,
                    "rhs_scale_norm": max(
                        self.descriptor.rhs_l2_norms[ordinal],
                        self.descriptor.rhs_near_zero_threshold,
                    ),
                    "target_residual_norm": state.last_target_residual_norm,
                    "quality_ratio": state.last_quality_ratio,
                    "iterations": state.last_iterations,
                    "block_receipt_ordinal": state.last_block_receipt_ordinal,
                    "setup_receipt_ordinal": state.last_setup_receipt_ordinal,
                    "action_receipt_ordinal": state.last_action_receipt_ordinal,
                }
                for ordinal, state in visible_states
            ],
            "blocks": json.loads(json.dumps(self._public_blocks)),
            "rhs_attempt_count": self._rhs_attempt_used,
            "setup_build_count": self._setup_build_used,
            "native_call_count": self._native_call_used,
            "proposal_count": self._proposal_used,
            "action_count": self._action_used,
            "time": {
                **dict(self._cost),
                "numerical_accounted_sec": self.numerical_accounted_sec,
                "worker_action_wall_sec": self._current_worker_action_wall_sec(),
                "retained_idle_sec": self._current_retained_idle_sec(),
                "session_end_to_end_wall_sec": max(
                    0.0, self._monotonic() - self._workload_wall_started
                ),
                "trusted_worker_elapsed_wall_sec": self._resource_elapsed_wall_sec,
                "trusted_worker_accounted_sec": (
                    self._resource_workload_accounted_sec
                ),
            },
            "memory": {
                "current_bytes": self._current_memory_bytes,
                "peak_bytes": self._peak_memory_bytes,
                "scope": self.descriptor.budget.rss_scope,
                "metric_kind": self._memory_metric_kind,
                "evidence_formal": self._peak_memory_all_formal is True,
                "evidence_methods": sorted(self._memory_evidence_methods),
                "task_count": self._resource_task_count,
            },
            "backend_native_process_peak_rss_bytes": (
                self._backend_native_peak_rss_bytes
            ),
            "resource_contract": {
                "memory_limit_bytes": memory_limit,
                "memory_scope": self.descriptor.budget.rss_scope,
                "required_memory_metric_kind": (
                    None if memory_limit is None else _FORMAL_MEMORY_METRIC
                ),
                "memory_evidence_available": memory_evidence_available,
                "memory_within_limit": memory_within_limit,
                "memory_formally_verified": memory_formally_verified,
                "deadline_within_limit": live_resource_reason is None,
                "satisfied": resource_contract_satisfied,
            },
            "receipt_count": len(self._receipts),
        }

    def audit_result(self) -> dict[str, Any]:
        """Return private integrity bindings; never place this in a model card."""

        return {
            "schema_version": "autopcg-workload-audit-result-v1",
            "descriptor_sha256": self.descriptor.descriptor_sha256,
            "state_sha256": self.state_sha256,
            "last_receipt_sha256": (
                self._receipts[-1]["receipt_sha256"]
                if self._receipts
                else None
            ),
            "receipt_count": len(self._receipts),
        }

    def close(self) -> dict[str, Any]:
        before = self._private_state()
        self._finish_retained_idle()
        self._end_native_action(suppress_errors=True)
        self._freeze_latest_action_time_delta()
        if self._phase != SessionPhase.TERMINAL:
            self._phase = SessionPhase.TERMINAL
            self._terminal_reason = "closed_by_controller"
            self._current_action = None
        close_failure: NativeSessionError | None = None
        try:
            try:
                self._drop_active_setup(reason="controller_close", record=False)
            except NativeSessionError as exc:
                close_failure = exc
                self._active_setup = None
        finally:
            backend_session = self._backend_session
            if backend_session is not None:
                try:
                    backend_session.close()
                except NativeSessionError as exc:
                    if close_failure is None:
                        close_failure = exc
                self._backend_session = None
                self._backend_session_id = None
        if close_failure is not None:
            resource_reason = self._native_resource_failure_reason(
                close_failure.failure_type
            )
            payload = {
                "stage": close_failure.stage,
                "failure_type": close_failure.failure_type,
                "infrastructure_failure": close_failure.infrastructure_failure,
                "message": str(close_failure),
            }
            if resource_reason is not None:
                self._phase = SessionPhase.TERMINAL
                self._terminal_reason = resource_reason
                self._latest_action_outcome = "resource_terminated"
                self._latest_action_failure = payload.copy()
                return self._public_event(self._append_receipt(
                    "resource_limit_exceeded",
                    {
                        **payload,
                        "terminal_reason": resource_reason,
                        "peak_memory_bytes": self._peak_memory_bytes,
                        "memory_metric_kind": self._memory_metric_kind,
                    },
                    state_before=before,
                ))
            self._append_receipt(
                "session_close_failed", payload, state_before=before
            )
            raise close_failure
        return self._public_event(self._append_receipt(
            "session_closed",
            {"terminal_reason": self._terminal_reason},
            state_before=before,
        ))

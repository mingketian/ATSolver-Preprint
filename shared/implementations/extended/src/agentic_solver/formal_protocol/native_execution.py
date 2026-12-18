"""Thin ATSolver adapter for the authoritative Trusted Workload Worker.

This module owns no numerical policy and performs no independent convergence
decision.  It binds one S/M workload unit to ``ManagedWorkloadWorker``, maps an
already-authorized ATSolver proposal to the exact native action contract, and
returns the worker's public verifier evidence plus its private audit envelope.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from agentic_linear_solver.trusted_workload_cli import (
    TRUSTED_WORKLOAD_RUN_SPEC_SCHEMA,
    prepare_run_spec,
)
from agentic_linear_solver.trusted_workload_worker import ManagedWorkloadWorker
from agentic_linear_solver.v3_design import canonical_array_sha256
from agentic_solver.formal_protocol.fingerprints import sparse_matrix_fingerprint
from agentic_solver.formal_protocol.native_actions import (
    NativeSolverConfigurationAction,
    native_preconditioner_name,
    native_solver_name,
)


@dataclass(frozen=True)
class NativeDriverSettings:
    """Controller-owned paths and resource mode; none are model-visible."""

    repository_root: Path
    hypre_executable: Path
    hypre_build_receipt: Path
    superlu_executable: Path
    superlu_build_receipt: Path
    formal_resources: bool
    cgroup_parent: Path | None
    cgroup_scope_mode: str
    resource_launcher: Path | None
    resource_launcher_sha256: str | None
    startup_timeout_sec: float = 60.0
    poll_interval_sec: float = 0.02

    @classmethod
    def from_environment(cls, repository_root: Path) -> "NativeDriverSettings":
        root = repository_root.resolve()
        hypre = Path(
            os.environ.get(
                "ATSOLVER_HYPRE_NATIVE_EXECUTABLE",
                root
                / ".hypre-native-deps/install/autopcg/bin/"
                "autopcg-hypre-native-solver",
            )
        ).resolve()
        superlu = Path(
            os.environ.get(
                "ATSOLVER_SUPERLU_SERIAL_EXECUTABLE",
                root
                / ".native-deps/install/autopcg/bin/"
                "autopcg-superlu-serial-session",
            )
        ).resolve()
        resource_mode = os.environ.get(
            "ATSOLVER_NATIVE_RESOURCE_MODE", "development"
        ).strip()
        if resource_mode not in {"development", "formal"}:
            raise ValueError(
                "ATSOLVER_NATIVE_RESOURCE_MODE must be development or formal"
            )
        formal = resource_mode == "formal"
        cgroup_scope_mode = os.environ.get(
            "ATSOLVER_NATIVE_CGROUP_SCOPE_MODE", "delegated"
        ).strip()
        if cgroup_scope_mode not in {
            "delegated",
            "slurm_external",
            "slurm_step_external",
        }:
            raise ValueError(
                "ATSOLVER_NATIVE_CGROUP_SCOPE_MODE must be delegated, "
                "slurm_external, or slurm_step_external"
            )
        if not formal and cgroup_scope_mode != "delegated":
            raise ValueError(
                "an external Slurm cgroup scope mode requires formal resources"
            )
        cgroup_raw = os.environ.get("ATSOLVER_NATIVE_CGROUP_PARENT")
        launcher_raw = os.environ.get("ATSOLVER_NATIVE_RESOURCE_LAUNCHER")
        launcher = Path(launcher_raw).resolve() if launcher_raw else None
        launcher_sha = _sha256_file(launcher) if launcher is not None else None
        if formal and (not cgroup_raw or launcher is None):
            raise ValueError(
                "formal native resources require ATSOLVER_NATIVE_CGROUP_PARENT "
                "and ATSOLVER_NATIVE_RESOURCE_LAUNCHER"
            )
        return cls(
            repository_root=root,
            hypre_executable=hypre,
            hypre_build_receipt=Path(f"{hypre}.receipt.json"),
            superlu_executable=superlu,
            superlu_build_receipt=Path(f"{superlu}.receipt.json"),
            formal_resources=formal,
            cgroup_parent=Path(cgroup_raw).resolve() if cgroup_raw else None,
            cgroup_scope_mode=cgroup_scope_mode,
            resource_launcher=launcher,
            resource_launcher_sha256=launcher_sha,
        )

    def validate_for_backends(self, backends: Sequence[str]) -> None:
        if self.formal_resources:
            _validate_formal_process_reaper()
        paths: list[tuple[str, Path, Path]] = []
        if "hypre_native_session" in backends:
            paths.append(
                ("hypre_native_session", self.hypre_executable, self.hypre_build_receipt)
            )
        if "superlu_serial_session" in backends:
            paths.append(
                (
                    "superlu_serial_session",
                    self.superlu_executable,
                    self.superlu_build_receipt,
                )
            )
        unsupported = sorted(
            set(backends) - {"hypre_native_session", "superlu_serial_session"}
        )
        if unsupported:
            raise ValueError(f"unsupported native backends: {unsupported}")
        for backend, executable, receipt in paths:
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise FileNotFoundError(f"{backend} executable is unavailable: {executable}")
            if not receipt.is_file():
                raise FileNotFoundError(f"{backend} build receipt is unavailable: {receipt}")
            validate_native_build_receipt_sources(receipt)


def validate_native_build_receipt_sources(receipt_path: Path) -> None:
    """Verify every source and build script declared by a native receipt."""
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid native build receipt: {receipt_path}") from exc
    sources = payload.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError(f"native build receipt has no source closure: {receipt_path}")
    for raw_path, expected_sha256 in sources.items():
        source_path = Path(str(raw_path))
        if (
            not isinstance(expected_sha256, str)
            or not source_path.is_file()
            or _sha256_file(source_path) != expected_sha256
        ):
            raise ValueError(
                f"native build receipt source closure drifted: {source_path}"
            )
    build_script = payload.get("build_script")
    if not isinstance(build_script, dict):
        raise ValueError(f"native build receipt has no build-script binding: {receipt_path}")
    script_path = Path(str(build_script.get("resolved_path") or ""))
    expected_script_sha256 = build_script.get("sha256")
    if (
        not isinstance(expected_script_sha256, str)
        or not script_path.is_file()
        or _sha256_file(script_path) != expected_script_sha256
    ):
        raise ValueError(f"native build receipt script drifted: {script_path}")


def validate_native_driver_binding(
    binding: Mapping[str, Any], settings: NativeDriverSettings
) -> None:
    """Fail closed unless runtime executables match the frozen plan binding."""

    payload = dict(binding)
    if payload.get("execution_platform") != "autopcg_native_v1":
        raise ValueError("native driver binding has the wrong execution platform")
    if "superlu_mt" in json.dumps(payload, sort_keys=True):
        raise ValueError("SuperLU_MT is forbidden in the final native study")
    observed = {
        "hypre": {
            "receipt_sha256": _sha256_file(settings.hypre_build_receipt),
            "executable_sha256": _sha256_file(settings.hypre_executable),
        },
        "superlu_serial": {
            "receipt_sha256": _sha256_file(settings.superlu_build_receipt),
            "executable_sha256": _sha256_file(settings.superlu_executable),
        },
    }
    for backend, values in observed.items():
        expected = dict(payload.get(backend) or {})
        for name, value in values.items():
            if expected.get(name) != value:
                raise ValueError(f"native {backend} {name} mismatch")


@dataclass(frozen=True)
class PrivateVerifiedSolutionBundle:
    """Controller-private, verifier-bound vectors for one accepted Q position."""

    values: tuple[np.ndarray | None, ...]
    source_receipt_sha256s: tuple[str | None, ...]
    source_operator_sha256: str
    coordinate_system_sha256: str
    source_sequence_position: int | None

    def __post_init__(self) -> None:
        if len(self.values) != len(self.source_receipt_sha256s) or not self.values:
            raise ValueError("private verified solution bundle members do not align")
        for name in ("source_operator_sha256", "coordinate_system_sha256"):
            value = getattr(self, name)
            if (
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"private verified solution bundle {name} is invalid")
        for vector, receipt in zip(
            self.values, self.source_receipt_sha256s, strict=True
        ):
            if vector is None:
                if receipt is not None:
                    raise ValueError("missing verified vector has a receipt")
                continue
            if (
                receipt is None
                or len(receipt) != 64
                or any(character not in "0123456789abcdef" for character in receipt)
            ):
                raise ValueError("verified vector receipt is invalid")
            array = np.asarray(vector)
            if array.dtype != np.dtype(np.float64) or array.ndim != 1 or not np.all(
                np.isfinite(array)
            ):
                raise ValueError("verified vector must be finite float64")


@dataclass(frozen=True)
class NativeActionEvidence:
    public_event: dict[str, Any]
    public_card: dict[str, Any]
    public_result: dict[str, Any]
    private_audit: dict[str, Any]
    action: dict[str, Any]
    target_ordinals: tuple[int, ...]
    action_rhs_results: tuple[dict[str, Any], ...]
    verified_solution_values: tuple[np.ndarray | None, ...] = ()
    private_verified_solution_bundle: PrivateVerifiedSolutionBundle | None = None

    @property
    def accepted(self) -> bool:
        return bool(self.public_result.get("contract_satisfied", False))

    @property
    def failure_label(self) -> str:
        if self.accepted:
            return "none"
        latest = (
            self.public_card.get("verified_feedback", {}).get("latest_action", {})
        )
        failure = latest.get("failure") or {}
        return str(
            failure.get("failure_type")
            or self.public_result.get("terminal_reason")
            or "coverage_shortfall"
        )


class TrustedWorkloadWorkerSession:
    """One isolated Trusted Workload Worker session for one S/M/Q unit."""

    def __init__(
        self,
        *,
        workload_id: str,
        cases: Sequence[Any],
        profiles: Sequence[Any],
        contract: Any,
        settings: NativeDriverSettings,
        coverage_weights: Sequence[float] | None = None,
        coordinate_system_sha256: str | None = None,
        sequence_position: int | None = None,
        initial_verified_solution_bundle: PrivateVerifiedSolutionBundle | None = None,
        remaining_workload_deadline_sec: float | None = None,
    ) -> None:
        if not cases or len(cases) != len(profiles):
            raise ValueError("native workload cases and profiles must align")
        if contract.regime not in {"S", "M", "Q"}:
            raise ValueError("native workload regime is unsupported")
        if contract.peak_memory_bytes is None:
            raise ValueError("native workloads require an explicit peak-memory budget")
        if contract.workload_deadline_sec is None:
            raise ValueError("native workloads require an explicit workload deadline")
        self._contract = contract
        self._bind_controller_deadline(remaining_workload_deadline_sec)
        fingerprints = {sparse_matrix_fingerprint(case.A) for case in cases}
        if len(fingerprints) != 1:
            raise ValueError("one native workload unit must use one identical matrix")
        settings.validate_for_backends(contract.available_backends)
        self._settings = settings
        self._coordinate_system_sha256 = coordinate_system_sha256
        self._coverage_weights = (
            None if coverage_weights is None else tuple(coverage_weights)
        )
        self._temporary = tempfile.TemporaryDirectory(prefix="atsolver-native-unit-")
        self._root = Path(self._temporary.name)
        os.chmod(self._root, 0o700)
        matrix_path = self._root / "operator.npz"
        rhs_path = self._root / "rhs.npy"
        self._solution_export_path = self._root / "verified-solutions.npy"
        matrix = sp.csr_matrix(cases[0].A, dtype=np.float64)
        rhs_values = np.column_stack(
            [np.asarray(case.rhs_vector(), dtype=np.float64) for case in cases]
        )
        # The teacher driver deliberately accepts only its canonical four-array
        # CSR envelope, not SciPy's extended save_npz metadata.
        np.savez(
            matrix_path,
            data=np.asarray(matrix.data, dtype=np.float64),
            indices=np.asarray(matrix.indices, dtype=np.int64),
            indptr=np.asarray(matrix.indptr, dtype=np.int64),
            shape=np.asarray(matrix.shape, dtype=np.int64),
        )
        np.save(rhs_path, rhs_values, allow_pickle=False)
        initial_bundle_metadata = None
        if initial_verified_solution_bundle is not None:
            if coordinate_system_sha256 is None:
                raise ValueError("Q warm start requires an explicit coordinate system")
            if (
                initial_verified_solution_bundle.coordinate_system_sha256
                != coordinate_system_sha256
            ):
                raise ValueError("Q warm-start coordinate systems do not match")
            if len(initial_verified_solution_bundle.values) != len(cases):
                raise ValueError("Q warm-start RHS count does not match current unit")
            if (
                sequence_position is None
                or initial_verified_solution_bundle.source_sequence_position
                != sequence_position - 1
            ):
                raise ValueError("Q warm start must come from the immediately prior position")
            seed_values = np.zeros((len(cases), matrix.shape[0]), dtype=np.float64)
            accepted_mask: list[bool] = []
            for ordinal, vector in enumerate(initial_verified_solution_bundle.values):
                accepted_mask.append(vector is not None)
                if vector is None:
                    continue
                array = np.asarray(vector, dtype=np.float64)
                if array.shape != (matrix.shape[0],) or not np.all(np.isfinite(array)):
                    raise ValueError("Q warm-start vector is incompatible with current system")
                seed_values[ordinal] = array
            seed_path = self._root / "initial-verified-solutions.npy"
            np.save(seed_path, seed_values, allow_pickle=False)
            initial_bundle_metadata = {
                "schema_version": "autopcg-private-q-warm-start-v1",
                "path": str(seed_path),
                "file_sha256": _sha256_file(seed_path),
                "array_sha256": canonical_array_sha256(seed_values),
                "shape": list(seed_values.shape),
                "accepted_mask": accepted_mask,
                "source_receipt_sha256s": list(
                    initial_verified_solution_bundle.source_receipt_sha256s
                ),
                "source_operator_sha256": (
                    initial_verified_solution_bundle.source_operator_sha256
                ),
                "source_coordinate_system_sha256": coordinate_system_sha256,
                "source_sequence_position": (
                    initial_verified_solution_bundle.source_sequence_position
                ),
                "target_sequence_position": sequence_position,
            }
        spec = _native_run_spec(
            workload_id=workload_id,
            matrix_path=matrix_path,
            rhs_path=rhs_path,
            profiles=profiles,
            contract=contract,
            settings=settings,
            coverage_weights=coverage_weights,
            private_solution_export_path=self._solution_export_path,
            coordinate_system_sha256=coordinate_system_sha256,
            sequence_position=sequence_position,
            initial_verified_solution_bundle=initial_bundle_metadata,
        )
        bootstrap, steps = prepare_run_spec(spec, source_directory=self._root)
        # prepare_run_spec validates a file-driven replay and therefore requires
        # one syntactic step.  The online controller uses only the validated
        # bootstrap; this sentinel is never submitted to the worker.
        if len(steps) != 1 or steps[0].get("action", {}).get("kind") != "stop":
            raise RuntimeError("online native bootstrap sentinel drifted")
        self._worker = ManagedWorkloadWorker(
            bootstrap,
            formal_resources=settings.formal_resources,
            cgroup_parent=settings.cgroup_parent,
            cgroup_scope_mode=settings.cgroup_scope_mode,
            resource_launcher_path=settings.resource_launcher,
            expected_resource_launcher_sha256=settings.resource_launcher_sha256,
            poll_interval_sec=settings.poll_interval_sec,
            startup_timeout_sec=settings.startup_timeout_sec,
        )
        self._rhs_count = len(cases)
        self._sequence_position = sequence_position
        self._advanced_with_retained_setup = False
        self._last_public_card = self._worker.public_initial_card
        self._closed = False

    @property
    def available(self) -> bool:
        return not self._closed

    def _bind_controller_deadline(self, remaining_sec: float | None) -> None:
        """Bind a private remaining allowance without changing the public contract."""
        if remaining_sec is not None and (
            isinstance(remaining_sec, bool)
            or not isinstance(remaining_sec, (int, float))
            or not math.isfinite(remaining_sec)
            or remaining_sec < 0
            or remaining_sec > self._contract.workload_deadline_sec
        ):
            raise ValueError("invalid controller remaining workload deadline")
        self._controller_remaining_sec = remaining_sec
        self._controller_bound_at = time.monotonic()
        self._current_transition_elapsed_sec = 0.0

    def _controller_action_timeout(self) -> float | None:
        remaining = self._controller_remaining_sec
        if remaining is None:
            return None
        if self._contract.workload_deadline_scope == "end_to_end_orchestration":
            elapsed = max(0.0, time.monotonic() - self._controller_bound_at)
        else:
            # Earlier actions are already deducted by the outer ledger. Only
            # this proposal's Q transition is additional numerical work here.
            elapsed = self._current_transition_elapsed_sec
        limits = [max(0.0, remaining - elapsed)]
        if self._contract.per_action_timeout_sec is not None:
            limits.append(max(0.0, self._contract.per_action_timeout_sec
                              - self._current_transition_elapsed_sec))
        return min(limits)

    @property
    def lifecycle_state(self) -> dict[str, Any]:
        """Return the bounded, identity-free worker lifecycle projection."""

        state = dict(self._last_public_card.get("lifecycle_state") or {})
        return {
            "retained_setup_session_available": state.get("active_setup") is not None,
            "clean_session_rebuild_required": state.get("active_setup") is None,
            "cross_matrix_setup_reuse_supported": True,
            "krylov_recycling_supported": True,
            "current_sequence_position": self._sequence_position,
            "native_worker_phase": state.get("phase"),
            "native_accepted_rhs_count": state.get("accepted_rhs"),
            "native_pending_rhs_count": state.get("pending_rhs"),
            "native_failed_rhs_count": state.get("failed_rhs"),
            "native_previous_verified_available": state.get(
                "previous_verified_available"
            ),
        }

    def lifecycle_violation(self, proposal: Any) -> str | None:
        """Mirror unit-scoped worker lifecycle legality before execution."""

        lifecycle = proposal.lifecycle
        if lifecycle is None:
            return "native_lifecycle_missing"
        if lifecycle.setup_operation not in {"build", "reuse_previous_matrix"}:
            return "native_batch_action_requires_build_or_q_reuse"
        if lifecycle.setup_operation == "reuse_previous_matrix":
            if self._sequence_position is None:
                return "cross_matrix_setup_reuse_requires_q"
            if native_solver_name(proposal.action) not in {"gmres", "fgmres"}:
                return "q_reuse_requires_gmres_or_fgmres"
            if native_preconditioner_name(proposal.action) == "none":
                return "q_reuse_requires_material_preconditioner"
        if lifecycle.krylov_recycle_dimension > 0:
            if lifecycle.setup_operation != "reuse_previous_matrix":
                return "krylov_recycling_requires_cross_matrix_setup_reuse"
            if native_solver_name(proposal.action) not in {"gmres", "fgmres"}:
                return "krylov_recycling_requires_gmres_or_fgmres"
        if lifecycle.rhs_per_setup > self._rhs_count:
            return "native_rhs_per_setup_exceeds_workload_unit"
        return None

    def advance_q_position(
        self,
        *,
        workload_id: str,
        cases: Sequence[Any],
        profiles: Sequence[Any],
        coverage_weights: Sequence[float] | None,
        target_sequence_position: int,
        recycle_dimension: int,
        remaining_workload_deadline_sec: float | None = None,
    ) -> dict[str, Any]:
        """Bind the next Q matrix to the same worker and native setup."""

        if self._closed:
            raise RuntimeError("native workload session is closed")
        self._bind_controller_deadline(remaining_workload_deadline_sec)
        transition_started = time.monotonic()
        if self._sequence_position is None:
            raise ValueError("cross-matrix advance is only defined for Q")
        if target_sequence_position != self._sequence_position + 1:
            raise ValueError("Q setup reuse requires the immediate next position")
        if not cases or len(cases) != len(profiles) or len(cases) != self._rhs_count:
            raise ValueError("next Q cases/profiles must preserve RHS cardinality")
        fingerprints = {sparse_matrix_fingerprint(case.A) for case in cases}
        if len(fingerprints) != 1:
            raise ValueError("one Q position must use one identical matrix")
        matrix = sp.csr_matrix(cases[0].A, dtype=np.float64)
        matrix_path = self._root / f"operator-q{target_sequence_position}.npz"
        rhs_path = self._root / f"rhs-q{target_sequence_position}.npy"
        np.savez(
            matrix_path,
            data=np.asarray(matrix.data, dtype=np.float64),
            indices=np.asarray(matrix.indices, dtype=np.int64),
            indptr=np.asarray(matrix.indptr, dtype=np.int64),
            shape=np.asarray(matrix.shape, dtype=np.int64),
        )
        rhs_values = np.column_stack(
            [np.asarray(case.rhs_vector(), dtype=np.float64) for case in cases]
        )
        np.save(rhs_path, rhs_values, allow_pickle=False)
        spec = _native_run_spec(
            workload_id=workload_id,
            matrix_path=matrix_path,
            rhs_path=rhs_path,
            profiles=profiles,
            contract=self._contract,
            settings=self._settings,
            coverage_weights=coverage_weights,
            private_solution_export_path=self._solution_export_path,
            coordinate_system_sha256=self._coordinate_system_sha256,
            sequence_position=target_sequence_position,
            initial_verified_solution_bundle=None,
        )
        bootstrap, steps = prepare_run_spec(spec, source_directory=self._root)
        if len(steps) != 1 or steps[0].get("action", {}).get("kind") != "stop":
            raise RuntimeError("online native bootstrap sentinel drifted")
        # Q transition preparation is charged by the runtime as setup work,
        # unlike fresh-session bootstrap. Deduct it before starting native RPC.
        self._current_transition_elapsed_sec = max(
            0.0, time.monotonic() - transition_started
        )
        timeout = self._controller_action_timeout()
        event = self._worker.advance_q_position(
            bootstrap,
            target_sequence_position=target_sequence_position,
            recycle_dimension=recycle_dimension,
            **({"timeout_sec": timeout} if timeout is not None else {}),
        )
        self._sequence_position = target_sequence_position
        self._advanced_with_retained_setup = True
        # The validated transition event already contains the new public card.
        # Do not add an unbounded control-plane read to the charged transition.
        self._last_public_card = dict(event["public_card"])
        self._current_transition_elapsed_sec = max(
            0.0, time.monotonic() - transition_started
        )
        return event

    @property
    def failure_audit(self) -> dict[str, Any]:
        """Return controller evidence after a fail-closed worker exception."""

        return self._worker.failure_audit

    def execute(self, proposal: Any) -> NativeActionEvidence:
        if self._closed:
            raise RuntimeError("native workload session is closed")
        action = native_workload_action(
            proposal,
            decision_rhs_count=self._rhs_count,
            setup_already_advanced=self._advanced_with_retained_setup,
        )
        target_ordinals = tuple(range(self._rhs_count))
        timeout = self._controller_action_timeout()
        event = self._worker.submit_action(
            action, **({"timeout_sec": timeout} if timeout is not None else {})
        )
        card = self._worker.public_card()
        result = self._worker.result()
        audit = self._worker.audit()
        rows_by_ordinal = {
            int(row["ordinal"]): dict(row)
            for row in result.get("rhs_results") or []
        }
        action_rows = tuple(
            rows_by_ordinal.get(
                ordinal,
                {
                    "ordinal": ordinal,
                    "status": "not_attempted",
                    "attempt_count": 0,
                    "accepted": False,
                },
            )
            for ordinal in target_ordinals
        )
        verified_solution_values: tuple[np.ndarray | None, ...] = tuple(
            None for _ in target_ordinals
        )
        private_bundle: PrivateVerifiedSolutionBundle | None = None
        if any(bool(row.get("accepted", False)) for row in action_rows):
            bundle = self._worker.export_verified_solution_bundle()
            private_bundle = _load_verified_solution_bundle(
                bundle,
                expected_path=self._solution_export_path,
                rhs_count=self._rhs_count,
                source_sequence_position=self._sequence_position,
            )
            verified_solution_values = private_bundle.values
        self._last_public_card = card
        self._advanced_with_retained_setup = False
        return NativeActionEvidence(
            public_event=event,
            public_card=card,
            public_result=result,
            private_audit=audit,
            action=action,
            target_ordinals=target_ordinals,
            action_rhs_results=action_rows,
            verified_solution_values=verified_solution_values,
            private_verified_solution_bundle=private_bundle,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._worker.close()
        finally:
            self._temporary.cleanup()

    def __enter__(self) -> "TrustedWorkloadWorkerSession":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _validate_formal_process_reaper(
    *,
    proc_root: Path = Path("/proc"),
    container_marker: Path = Path("/.dockerenv"),
) -> None:
    """Reject formal containers that cannot reap orphaned native children."""

    if not container_marker.exists():
        return
    try:
        pid1_name = (proc_root / "1" / "comm").read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError("formal container PID 1 identity is unavailable") from exc
    if pid1_name not in {"docker-init", "tini", "init", "systemd"}:
        raise RuntimeError(
            "formal container requires a PID 1 child reaper "
            f"(observed {pid1_name or 'empty'})"
        )
    zombies: list[int] = []
    for stat_path in proc_root.glob("[0-9]*/stat"):
        try:
            raw = stat_path.read_text(encoding="utf-8")
            suffix = raw[raw.rfind(")") + 2 :].split()
            if len(suffix) >= 2 and suffix[0] == "Z" and int(suffix[1]) == 1:
                zombies.append(int(stat_path.parent.name))
        except (OSError, ValueError):
            continue
    if zombies:
        raise RuntimeError(
            "formal container has unreaped PID 1 children: "
            + ",".join(str(pid) for pid in sorted(zombies))
        )


def native_workload_action(
    proposal: Any,
    *,
    decision_rhs_count: int,
    setup_already_advanced: bool = False,
) -> dict[str, Any]:
    action = proposal.action
    lifecycle = proposal.lifecycle
    if not isinstance(action, NativeSolverConfigurationAction) or lifecycle is None:
        raise ValueError("native execution requires one native typed action")
    if lifecycle.setup_operation == "reuse_previous_matrix":
        if not setup_already_advanced:
            raise ValueError("native Q setup must be advanced before reuse execution")
        worker_setup_operation = "reuse"
    elif lifecycle.setup_operation == "build":
        if setup_already_advanced:
            raise ValueError("advanced native Q setup must be consumed as reuse")
        worker_setup_operation = "build"
    else:
        raise ValueError(
            "native ATSolver actions must start with setup build unless the Q "
            "driver has already advanced a retained setup"
        )
    if isinstance(decision_rhs_count, bool) or not isinstance(decision_rhs_count, int):
        raise ValueError("native decision_rhs_count must be an integer")
    if decision_rhs_count < 1:
        raise ValueError("native decision_rhs_count must be positive")
    initial_guess = {
        "zero": "zero",
        "previous_verified_solution": "previous_verified",
        "previous_verified_else_zero": "previous_verified_else_zero",
        "not_applicable": "not_applicable",
    }.get(lifecycle.initial_guess)
    if initial_guess is None:
        raise ValueError("native initial-guess policy is unsupported")
    return {
        "schema_version": "autopcg-workload-action-v1",
        "kind": "execute",
        "rhs_selector": "pending_in_order",
        "decision_scope": {"mode": "count", "rhs_count": decision_rhs_count},
        "solver": {
            "backend": action.backend,
            "configuration": action.configuration,
        },
        "lifecycle": {
            "setup_operation": worker_setup_operation,
            "rhs_per_setup": lifecycle.rhs_per_setup,
            "native_rhs_block_size": lifecycle.native_rhs_block_size,
            "initial_guess": initial_guess,
        },
    }


def _native_run_spec(
    *,
    workload_id: str,
    matrix_path: Path,
    rhs_path: Path,
    profiles: Sequence[Any],
    contract: Any,
    settings: NativeDriverSettings,
    coverage_weights: Sequence[float] | None,
    private_solution_export_path: Path,
    coordinate_system_sha256: str | None,
    sequence_position: int | None,
    initial_verified_solution_bundle: Mapping[str, Any] | None,
) -> dict[str, Any]:
    trusted_spd = all(
        profile.spd_confidence == "high"
        and profile.symmetry_error is not None
        and float(profile.symmetry_error) <= 1.0e-10
        for profile in profiles
    )
    symmetric = all(
        profile.symmetry_error is not None
        and float(profile.symmetry_error) <= 1.0e-10
        for profile in profiles
    )
    legal_class = (
        "assembled_spd"
        if trusted_spd
        else "assembled_symmetric_indefinite"
        if symmetric
        else "assembled_nonsymmetric"
    )
    rhs_count = len(profiles)
    unit_weights = list(coverage_weights) if coverage_weights is not None else None
    if unit_weights is not None and len(unit_weights) != rhs_count:
        raise ValueError("native unit coverage weights must align with its RHS count")
    coverage = (
        {"mode": "all_required"}
        if unit_weights is None
        and abs(float(contract.coverage_threshold) - 1.0) <= 1.0e-15
        else {
            "mode": "weighted",
            "weights": list(unit_weights or [1.0] * rhs_count),
            "threshold": float(contract.coverage_threshold),
        }
    )
    execution_budget = int(contract.trusted_execution_budget)
    backends: list[dict[str, Any]] = []
    for backend in contract.available_backends:
        if backend == "hypre_native_session":
            backends.append(
                {
                    "kind": backend,
                    "executable": str(settings.hypre_executable),
                    "build_receipt": str(settings.hypre_build_receipt),
                }
            )
        elif backend == "superlu_serial_session":
            backends.append(
                {
                    "kind": backend,
                    "executable": str(settings.superlu_executable),
                    "build_receipt": str(settings.superlu_build_receipt),
                    "temporary_root": None,
                }
            )
    return {
        "schema_version": TRUSTED_WORKLOAD_RUN_SPEC_SCHEMA,
        "workload": {
            "workload_id": _safe_native_workload_id(workload_id),
            "matrix_path": str(matrix_path),
            "rhs_path": str(rhs_path),
            "structure_authority": {
                "schema_version": "atsolver-native-structure-authority-v1",
                "source": "trusted ATSolver matrix-analysis agent",
                "matrix_fingerprint_sha256": _canonical_npz_fingerprint(matrix_path),
            },
            "trusted_legal_class": legal_class,
            "trusted_spd_certified": trusted_spd,
            "symmetry_gate": 1.0e-10,
            "rhs_near_zero_threshold": 1.0e-30,
            "arrival": {
                "mode": "batch",
                "initially_available_rhs": "all",
                "expose_total_rhs": True,
            },
            "policy_mode": "agentic",
            "coverage": coverage,
            "budget": {
                "proposal_limit": execution_budget,
                "action_limit": execution_budget,
                "rhs_attempt_limit": execution_budget * rhs_count,
                "setup_build_limit": execution_budget * rhs_count,
                "native_call_limit": execution_budget * rhs_count,
                "memory_limit_bytes": int(contract.peak_memory_bytes),
                "action_timeout_sec": contract.per_action_timeout_sec,
                "workload_timeout_sec": float(contract.workload_deadline_sec),
                "deadline_scope": (
                    "numerical_worker"
                    if contract.workload_deadline_scope == "trusted_numerical_worker"
                    else "end_to_end"
                ),
            },
            "target": {"rtol": float(contract.target_tolerance), "atol": 0.0},
            "execution_contract": {
                "schema_version": "atsolver-native-execution-contract-v1",
                "execution_platform": "autopcg_native_v1",
                "formal_resource_mode": settings.formal_resources,
                "time_contract_scope": contract.time_contract_scope,
                "memory_contract_scope": contract.memory_contract_scope,
                "private_solution_export_path": str(private_solution_export_path),
                "coordinate_system_sha256": coordinate_system_sha256,
                "sequence_position": 0 if sequence_position is None else sequence_position,
                "q_cross_matrix_lifecycle_enabled": contract.regime == "Q",
                "verified_initial_guess_bundle": (
                    None
                    if initial_verified_solution_bundle is None
                    else dict(initial_verified_solution_bundle)
                ),
            },
        },
        "backends": backends,
        "steps": [
            {
                "kind": "agent_action",
                "action": {
                    "schema_version": "autopcg-workload-action-v1",
                    "kind": "stop",
                },
            }
        ],
    }


def _load_verified_solution_bundle(
    metadata: Mapping[str, Any],
    *,
    expected_path: Path,
    rhs_count: int,
    source_sequence_position: int | None,
) -> PrivateVerifiedSolutionBundle:
    if metadata.get("schema_version") != "autopcg-private-verified-solution-bundle-v1":
        raise ValueError("private verified solution bundle schema drifted")
    if Path(str(metadata.get("path") or "")) != expected_path:
        raise ValueError("private verified solution bundle path drifted")
    if not expected_path.is_file() or expected_path.is_symlink():
        raise ValueError("private verified solution bundle is unavailable")
    if _sha256_file(expected_path) != metadata.get("file_sha256"):
        raise ValueError("private verified solution bundle file hash drifted")
    values = np.load(expected_path, allow_pickle=False)
    values = np.asarray(values)
    shape = metadata.get("shape")
    if (
        values.dtype != np.dtype(np.float64)
        or values.ndim != 2
        or values.shape[0] != rhs_count
        or list(values.shape) != shape
        or canonical_array_sha256(values) != metadata.get("array_sha256")
    ):
        raise ValueError("private verified solution bundle array drifted")
    mask = metadata.get("accepted_mask")
    receipts = metadata.get("source_receipt_sha256s")
    if (
        not isinstance(mask, list)
        or len(mask) != rhs_count
        or any(type(item) is not bool for item in mask)
        or not isinstance(receipts, list)
        or len(receipts) != rhs_count
    ):
        raise ValueError("private verified solution bundle metadata drifted")
    output: list[np.ndarray | None] = []
    for ordinal, accepted in enumerate(mask):
        if accepted:
            if (
                not isinstance(receipts[ordinal], str)
                or len(receipts[ordinal]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in receipts[ordinal]
                )
            ):
                raise ValueError("verified solution receipt binding is invalid")
            vector = np.ascontiguousarray(values[ordinal], dtype=np.float64)
            if not np.all(np.isfinite(vector)):
                raise ValueError("verified solution export is non-finite")
            vector.setflags(write=False)
            output.append(vector)
        else:
            if receipts[ordinal] is not None:
                raise ValueError("unaccepted solution has a receipt binding")
            output.append(None)
    return PrivateVerifiedSolutionBundle(
        values=tuple(output),
        source_receipt_sha256s=tuple(receipts),
        source_operator_sha256=str(metadata.get("operator_sha256") or ""),
        coordinate_system_sha256=str(
            metadata.get("coordinate_system_sha256") or ""
        ),
        source_sequence_position=source_sequence_position,
    )


def _safe_native_workload_id(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "._-" else "-" for character in value)
    cleaned = cleaned.strip("-._") or "atsolver-workload"
    if not cleaned[0].isalnum():
        cleaned = f"atsolver-{cleaned}"
    return cleaned[:128]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_npz_fingerprint(path: Path) -> str:
    with np.load(path, allow_pickle=False) as arrays:
        matrix = sp.csr_matrix(
            (arrays["data"], arrays["indices"], arrays["indptr"]),
            shape=tuple(int(value) for value in arrays["shape"]),
        )
    return sparse_matrix_fingerprint(matrix)


__all__ = [
    "NativeActionEvidence",
    "NativeDriverSettings",
    "PrivateVerifiedSolutionBundle",
    "TrustedWorkloadWorkerSession",
    "native_workload_action",
    "validate_native_build_receipt_sources",
    "validate_native_driver_binding",
]

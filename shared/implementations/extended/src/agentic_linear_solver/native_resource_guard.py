"""Resource enforcement for long-lived native solver processes.

Formal Linux runs use either a caller-provided delegated cgroup-v2 parent, an
externally managed Slurm cgroup-v2 scope, or one fresh nested Slurm step per
trusted workload.  The kernel then enforces ``memory.max`` and exposes
``memory.peak``.  A development-only fallback sums RSS over the Linux ``/proc``
descendant tree; that sampler is useful for debugging but cannot observe
arbitrarily short allocation spikes and is therefore never labelled formal
evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, BinaryIO, Callable, Mapping, Sequence
from .exec_descriptor import exec_path_for_descriptor


CGROUP_V2_MAGIC = "cgroup2"
CGROUP_SCOPE_MODES = frozenset(
    {"delegated", "slurm_external", "slurm_step_external"}
)


class NativeResourceGuardError(RuntimeError):
    """The resource guard could not establish or maintain its contract."""


@dataclass(frozen=True)
class NativeResourceLimits:
    memory_limit_bytes: int
    wall_time_limit_sec: float | None
    action_time_limit_sec: float | None = None
    process_limit: int = 64
    poll_interval_sec: float = 0.02
    workload_time_scope: str = "end_to_end"

    def __post_init__(self) -> None:
        if type(self.memory_limit_bytes) is not int or self.memory_limit_bytes < 1:
            raise NativeResourceGuardError(
                "memory_limit_bytes must be a positive integer"
            )
        if self.wall_time_limit_sec is not None:
            if type(self.wall_time_limit_sec) not in {int, float}:
                raise NativeResourceGuardError(
                    "wall_time_limit_sec must be numeric or null"
                )
            wall = float(self.wall_time_limit_sec)
            if not math.isfinite(wall) or wall <= 0.0:
                raise NativeResourceGuardError(
                    "wall_time_limit_sec must be finite and positive"
                )
        if self.action_time_limit_sec is not None:
            if type(self.action_time_limit_sec) not in {int, float}:
                raise NativeResourceGuardError(
                    "action_time_limit_sec must be numeric or null"
                )
            action = float(self.action_time_limit_sec)
            if not math.isfinite(action) or action <= 0.0:
                raise NativeResourceGuardError(
                    "action_time_limit_sec must be finite and positive"
                )
        if type(self.process_limit) is not int or not 1 <= self.process_limit <= 4096:
            raise NativeResourceGuardError("process_limit must be in [1, 4096]")
        if type(self.poll_interval_sec) not in {int, float}:
            raise NativeResourceGuardError("poll_interval_sec must be numeric")
        interval = float(self.poll_interval_sec)
        if not math.isfinite(interval) or not 0.001 <= interval <= 1.0:
            raise NativeResourceGuardError(
                "poll_interval_sec must be finite and in [0.001, 1.0]"
            )
        if self.workload_time_scope not in {
            "end_to_end",
            "numerical_worker",
            "no_time_budget",
        }:
            raise NativeResourceGuardError(
                "workload_time_scope must be 'end_to_end', 'numerical_worker', "
                "or 'no_time_budget'"
            )
        if self.workload_time_scope == "no_time_budget":
            if (
                self.wall_time_limit_sec is not None
                or self.action_time_limit_sec is not None
            ):
                raise NativeResourceGuardError(
                    "no_time_budget requires null action and workload time limits"
                )
        elif self.wall_time_limit_sec is None:
            raise NativeResourceGuardError(
                "a timed workload scope requires wall_time_limit_sec"
            )


@dataclass(frozen=True)
class NativeResourceSnapshot:
    measurement_source: str
    formal: bool
    current_memory_bytes: int
    peak_memory_bytes: int
    process_count: int
    elapsed_wall_sec: float
    workload_accounted_sec: float
    action_elapsed_wall_sec: float | None
    memory_events: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_source": self.measurement_source,
            "formal": self.formal,
            "current_memory_bytes": self.current_memory_bytes,
            "peak_memory_bytes": self.peak_memory_bytes,
            "process_count": self.process_count,
            "elapsed_wall_sec": self.elapsed_wall_sec,
            "workload_accounted_sec": self.workload_accounted_sec,
            "action_elapsed_wall_sec": self.action_elapsed_wall_sec,
            "memory_events": dict(self.memory_events),
        }


@dataclass(frozen=True)
class NativeResourceViolation:
    kind: str
    observed: int | float
    limit: int | float

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "observed": self.observed, "limit": self.limit}


@dataclass(frozen=True)
class GuardedSubprocessReceipt:
    returncode: int
    pid: int
    wall_time_sec: float
    resource_snapshot: NativeResourceSnapshot | None
    violation: NativeResourceViolation | None
    monitor_error: str | None
    pre_exec_launcher_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "pid": self.pid,
            "wall_time_sec": self.wall_time_sec,
            "resource_snapshot": (
                None
                if self.resource_snapshot is None
                else self.resource_snapshot.to_dict()
            ),
            "violation": None if self.violation is None else self.violation.to_dict(),
            "monitor_error": self.monitor_error,
            "pre_exec_launcher_sha256": self.pre_exec_launcher_sha256,
        }


def _sha256_fd(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            return digest.hexdigest()
        digest.update(chunk)
        offset += len(chunk)


def _open_hash_bound_executable(
    path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
) -> tuple[int, str]:
    """Open, hash, and retain the exact executable later passed to ``exec``."""

    try:
        info = path.lstat()
    except OSError as exc:
        raise NativeResourceGuardError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or not os.access(path, os.X_OK):
        raise NativeResourceGuardError(
            f"{label} must be an executable regular non-symlink file"
        )
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise NativeResourceGuardError(f"cannot open {label}") from exc
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or (opened.st_dev, opened.st_ino, opened.st_size)
            != (info.st_dev, info.st_ino, info.st_size)
        ):
            raise NativeResourceGuardError(
                f"{label} changed while its executable descriptor was opened"
            )
        observed = _sha256_fd(descriptor)
        if expected_sha256 is not None and observed != expected_sha256:
            raise NativeResourceGuardError(f"{label} hash mismatch")
        return descriptor, observed
    except BaseException:
        os.close(descriptor)
        raise


def _sha256_regular_executable(path: Path, *, label: str) -> str:
    descriptor, digest = _open_hash_bound_executable(path, label=label)
    os.close(descriptor)
    return digest


def _read_positive_int(path: Path, *, label: str, allow_zero: bool = True) -> int:
    try:
        text = path.read_text(encoding="ascii").strip()
        value = int(text)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise NativeResourceGuardError(f"cannot read {label}") from exc
    if value < 0 or (not allow_zero and value == 0):
        raise NativeResourceGuardError(f"{label} is invalid")
    return value


def _parse_keyed_counters(text: str, *, label: str) -> dict[str, int]:
    counters: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 2 or fields[0] in counters:
            raise NativeResourceGuardError(f"{label} has an invalid layout")
        try:
            value = int(fields[1])
        except ValueError as exc:
            raise NativeResourceGuardError(f"{label} has a non-integer value") from exc
        if value < 0:
            raise NativeResourceGuardError(f"{label} has a negative value")
        counters[fields[0]] = value
    return counters


def _cgroup2_mounts() -> tuple[Path, ...]:
    mounts: list[Path] = []
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise NativeResourceGuardError("cannot inspect cgroup mounts") from exc
    for line in lines:
        fields = line.split()
        try:
            separator = fields.index("-")
        except ValueError:
            continue
        if separator + 1 < len(fields) and fields[separator + 1] == CGROUP_V2_MAGIC:
            if len(fields) < 5:
                raise NativeResourceGuardError("mountinfo cgroup entry is malformed")
            mounts.append(Path(fields[4]).resolve())
    return tuple(mounts)


def _process_cgroup_v2_path(pid: int, *, proc_root: Path) -> Path:
    if type(pid) is not int or pid <= 0:
        raise NativeResourceGuardError("cgroup membership PID is invalid")
    try:
        lines = (proc_root / str(pid) / "cgroup").read_text(
            encoding="ascii"
        ).splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise NativeResourceGuardError("cannot inspect process cgroup membership") from exc
    unified: list[Path] = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[0] == "0" and fields[1] == "":
            candidate = Path(fields[2])
            if not candidate.is_absolute() or ".." in candidate.parts:
                raise NativeResourceGuardError(
                    "process cgroup-v2 membership path is invalid"
                )
            unified.append(candidate)
    if len(unified) != 1:
        raise NativeResourceGuardError(
            "process must have exactly one unified cgroup-v2 membership"
        )
    return unified[0]


def _read_cgroup_limit(path: Path, *, label: str) -> int | None:
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise NativeResourceGuardError(f"cannot read {label}") from exc
    if text == "max":
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise NativeResourceGuardError(f"{label} is invalid") from exc
    if value < 1:
        raise NativeResourceGuardError(f"{label} is invalid")
    return value


def _is_beneath(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


class _CgroupV2Scope:
    def __init__(self, parent: Path, limits: NativeResourceLimits) -> None:
        self._parent = parent
        self._limits = limits
        self.path: Path | None = None

    def create(self) -> Path:
        try:
            info = self._parent.lstat()
        except OSError as exc:
            raise NativeResourceGuardError("delegated cgroup parent is unavailable") from exc
        if self._parent.is_symlink() or not stat.S_ISDIR(info.st_mode):
            raise NativeResourceGuardError(
                "delegated cgroup parent must be a non-symlink directory"
            )
        resolved = self._parent.resolve(strict=True)
        if not any(_is_beneath(resolved, mount) for mount in _cgroup2_mounts()):
            raise NativeResourceGuardError("delegated parent is not on cgroup v2")
        try:
            controllers = set(
                (resolved / "cgroup.controllers").read_text(encoding="ascii").split()
            )
        except (OSError, UnicodeDecodeError) as exc:
            raise NativeResourceGuardError("cannot read delegated cgroup controllers") from exc
        if not {"memory", "pids"}.issubset(controllers):
            raise NativeResourceGuardError(
                "delegated cgroup parent lacks memory and pids controllers"
            )
        name = f"autopcg-{os.getpid()}-{uuid.uuid4().hex}"
        child = resolved / name
        try:
            child.mkdir(mode=0o700)
            required = (
                child / "memory.max",
                child / "memory.current",
                child / "memory.peak",
                child / "memory.events",
                child / "pids.max",
                child / "pids.current",
                child / "pids.events",
                child / "cgroup.procs",
            )
            if not all(path.exists() for path in required):
                raise NativeResourceGuardError(
                    "delegated cgroup did not activate memory and pids controllers"
                )
            (child / "memory.max").write_text(
                f"{self._limits.memory_limit_bytes}\n", encoding="ascii"
            )
            swap_limit = child / "memory.swap.max"
            if swap_limit.exists():
                swap_limit.write_text("0\n", encoding="ascii")
            (child / "pids.max").write_text(
                f"{self._limits.process_limit}\n", encoding="ascii"
            )
            oom_group = child / "memory.oom.group"
            if oom_group.exists():
                oom_group.write_text("1\n", encoding="ascii")
        except Exception:
            try:
                child.rmdir()
            except OSError:
                pass
            raise
        self.path = child
        return child

    def attach(self, pid: int) -> None:
        if self.path is None:
            raise NativeResourceGuardError("cgroup scope was not created")
        try:
            (self.path / "cgroup.procs").write_text(f"{pid}\n", encoding="ascii")
        except OSError as exc:
            raise NativeResourceGuardError("cannot attach native process to cgroup") from exc

    def sample(self) -> tuple[int, int, int, dict[str, int]]:
        if self.path is None:
            raise NativeResourceGuardError("cgroup scope was not created")
        current = _read_positive_int(
            self.path / "memory.current", label="cgroup memory.current"
        )
        peak = _read_positive_int(
            self.path / "memory.peak", label="cgroup memory.peak"
        )
        pids = _read_positive_int(
            self.path / "pids.current", label="cgroup pids.current"
        )
        try:
            events_text = (self.path / "memory.events").read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError) as exc:
            raise NativeResourceGuardError("cannot read cgroup memory.events") from exc
        events = _parse_keyed_counters(events_text, label="cgroup memory.events")
        try:
            pids_events_text = (self.path / "pids.events").read_text(
                encoding="ascii"
            )
        except (OSError, UnicodeDecodeError) as exc:
            raise NativeResourceGuardError("cannot read cgroup pids.events") from exc
        pids_events = _parse_keyed_counters(
            pids_events_text, label="cgroup pids.events"
        )
        events.update(
            {f"pids_{key}": value for key, value in pids_events.items()}
        )
        if peak < current:
            raise NativeResourceGuardError("cgroup memory.peak is below memory.current")
        return current, peak, pids, events

    def kill(self) -> bool:
        if self.path is None:
            return False
        kill_path = self.path / "cgroup.kill"
        if not kill_path.exists():
            return False
        try:
            kill_path.write_text("1\n", encoding="ascii")
        except OSError:
            return False
        return True

    def close(self) -> None:
        if self.path is None:
            return
        path = self.path
        self.path = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                if _read_positive_int(
                    path / "pids.current", label="cgroup pids.current"
                ) == 0:
                    break
            except NativeResourceGuardError:
                break
            time.sleep(0.02)
        try:
            path.rmdir()
        except OSError as exc:
            raise NativeResourceGuardError("cannot remove empty cgroup scope") from exc


class _SlurmExternalCgroupV2Scope:
    """Read and verify one root-managed Slurm cgroup-v2 resource scope.

    Slurm places the batch/task process beneath a root-owned scope whose
    ``memory.max`` is the memory requested for that step.  The solver cannot
    create a delegated child there, so this adapter verifies exact kernel
    enforcement and membership, samples the parent scope conservatively, and
    never writes to or removes scheduler-owned state.
    """

    def __init__(
        self,
        scope: Path,
        limits: NativeResourceLimits,
        *,
        proc_root: Path = Path("/proc"),
    ) -> None:
        self._scope = scope
        self._limits = limits
        self._proc_root = proc_root
        self.path: Path | None = None
        self._mount: Path | None = None
        self._baseline_memory_events: dict[str, int] | None = None
        self._baseline_pids_events: dict[str, int] | None = None
        self._has_cgroup_pids_accounting = False
        self._controller_pid: int | None = None
        self._attached_pid: int | None = None

    def _membership_path(self, pid: int) -> Path:
        if self._mount is None:
            raise NativeResourceGuardError("Slurm cgroup scope was not prepared")
        relative = _process_cgroup_v2_path(pid, proc_root=self._proc_root)
        try:
            membership = (self._mount / relative.relative_to("/")).resolve(
                strict=True
            )
        except (OSError, ValueError) as exc:
            raise NativeResourceGuardError(
                "cannot resolve process cgroup-v2 membership"
            ) from exc
        return membership

    def _read_events(self) -> tuple[dict[str, int], dict[str, int]]:
        if self.path is None:
            raise NativeResourceGuardError("Slurm cgroup scope was not prepared")
        try:
            memory_text = (self.path / "memory.events").read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError) as exc:
            raise NativeResourceGuardError(
                "cannot read externally managed cgroup events"
            ) from exc
        pids_text = ""
        if self._has_cgroup_pids_accounting:
            try:
                pids_text = (self.path / "pids.events").read_text(encoding="ascii")
            except (OSError, UnicodeDecodeError) as exc:
                raise NativeResourceGuardError(
                    "cannot read externally managed cgroup pids events"
                ) from exc
        return (
            _parse_keyed_counters(memory_text, label="cgroup memory.events"),
            (
                _parse_keyed_counters(pids_text, label="cgroup pids.events")
                if self._has_cgroup_pids_accounting
                else {}
            ),
        )

    @staticmethod
    def _event_delta(
        current: Mapping[str, int], baseline: Mapping[str, int], *, label: str
    ) -> dict[str, int]:
        if set(current) != set(baseline):
            raise NativeResourceGuardError(f"{label} keys changed during execution")
        result: dict[str, int] = {}
        for key, value in current.items():
            previous = baseline[key]
            if value < previous:
                raise NativeResourceGuardError(
                    f"{label} counter decreased during execution"
                )
            result[key] = value - previous
        return result

    def create(self) -> Path:
        try:
            info = self._scope.lstat()
        except OSError as exc:
            raise NativeResourceGuardError(
                "externally managed Slurm cgroup scope is unavailable"
            ) from exc
        if self._scope.is_symlink() or not stat.S_ISDIR(info.st_mode):
            raise NativeResourceGuardError(
                "externally managed Slurm cgroup scope must be a non-symlink directory"
            )
        resolved = self._scope.resolve(strict=True)
        containing_mounts = tuple(
            mount for mount in _cgroup2_mounts() if _is_beneath(resolved, mount)
        )
        if not containing_mounts:
            raise NativeResourceGuardError(
                "externally managed Slurm scope is not on cgroup v2"
            )
        self._mount = max(containing_mounts, key=lambda item: len(item.parts))
        self.path = resolved
        controller_pid = os.getpid()
        membership = self._membership_path(controller_pid)
        if not _is_beneath(membership, resolved):
            raise NativeResourceGuardError(
                "controller is not contained by the externally managed Slurm scope"
            )
        self._controller_pid = controller_pid
        required = (
            resolved / "memory.max",
            resolved / "memory.current",
            resolved / "memory.peak",
            resolved / "memory.events",
        )
        if not all(path.is_file() for path in required):
            raise NativeResourceGuardError(
                "externally managed Slurm scope lacks memory accounting"
            )
        pids_files = (resolved / "pids.current", resolved / "pids.events")
        pids_file_presence = tuple(path.is_file() for path in pids_files)
        if len(set(pids_file_presence)) != 1:
            raise NativeResourceGuardError(
                "externally managed Slurm scope has partial pids accounting"
            )
        self._has_cgroup_pids_accounting = all(pids_file_presence)
        enforced_memory = _read_cgroup_limit(
            resolved / "memory.max", label="Slurm cgroup memory.max"
        )
        if enforced_memory != self._limits.memory_limit_bytes:
            raise NativeResourceGuardError(
                "Slurm cgroup memory.max must exactly match the workload contract"
            )
        memory_events, pids_events = self._read_events()
        self._baseline_memory_events = memory_events
        self._baseline_pids_events = pids_events
        return resolved

    def attach(self, pid: int) -> None:
        if self.path is None:
            raise NativeResourceGuardError("Slurm cgroup scope was not prepared")
        membership = self._membership_path(pid)
        if not _is_beneath(membership, self.path):
            raise NativeResourceGuardError(
                "native process did not inherit the externally managed Slurm scope"
            )
        self._attached_pid = pid

    def sample(
        self, *, after_attached_process_exit: bool = False
    ) -> tuple[int, int, int, dict[str, int]]:
        if (
            self.path is None
            or self._baseline_memory_events is None
            or self._baseline_pids_events is None
        ):
            raise NativeResourceGuardError("Slurm cgroup scope was not prepared")
        if self._attached_pid is None or self._controller_pid is None:
            raise NativeResourceGuardError(
                "Slurm cgroup process-group monitor is not attached"
            )
        controller_membership = self._membership_path(self._controller_pid)
        if not _is_beneath(controller_membership, self.path):
            raise NativeResourceGuardError(
                "controller left the externally managed Slurm scope"
            )
        if not after_attached_process_exit:
            membership = self._membership_path(self._attached_pid)
            if not _is_beneath(membership, self.path):
                raise NativeResourceGuardError(
                    "native process left the externally managed Slurm scope"
                )
        enforced_memory = _read_cgroup_limit(
            self.path / "memory.max", label="Slurm cgroup memory.max"
        )
        if enforced_memory != self._limits.memory_limit_bytes:
            raise NativeResourceGuardError(
                "Slurm cgroup memory.max changed during execution"
            )
        current = _read_positive_int(
            self.path / "memory.current", label="cgroup memory.current"
        )
        peak = _read_positive_int(
            self.path / "memory.peak", label="cgroup memory.peak"
        )
        # Slurm's externally managed scope also contains the trusted
        # controller, and can contain short-lived scheduler helpers.  The
        # protocol process ceiling and residual-worker check apply to the
        # isolated native worker process group, not to the whole Slurm step.
        # Kernel pids.events is still retained below as conservative evidence.
        pids = len(
            _process_group_members(
                self._attached_pid,
                proc_root=self._proc_root,
            )
        )
        memory_events, pids_events = self._read_events()
        events = self._event_delta(
            memory_events,
            self._baseline_memory_events,
            label="cgroup memory.events",
        )
        if self._has_cgroup_pids_accounting:
            pids_delta = self._event_delta(
                pids_events,
                self._baseline_pids_events,
                label="cgroup pids.events",
            )
            events.update({f"pids_{key}": value for key, value in pids_delta.items()})
        if peak < current:
            raise NativeResourceGuardError("cgroup memory.peak is below memory.current")
        return current, peak, pids, events

    def kill(self) -> bool:
        # The scheduler-owned scope also contains the controller.  Killing the
        # whole scope would destroy the evidence writer, so termination falls
        # back to the worker's isolated process group.
        return False

    def close(self) -> None:
        self.path = None
        self._mount = None
        self._controller_pid = None
        self._attached_pid = None


def _read_private_key_value_receipt(
    path: Path, *, expected_schema: str
) -> dict[str, str]:
    try:
        info = path.lstat()
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise NativeResourceGuardError("cannot read Slurm-step resource receipt") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise NativeResourceGuardError("Slurm-step resource receipt is not private")
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if not separator or not key or not value or key in values:
            raise NativeResourceGuardError("Slurm-step resource receipt is malformed")
        values[key] = value
    if values.get("schema") != expected_schema:
        raise NativeResourceGuardError("Slurm-step resource receipt schema mismatch")
    return values


class _SlurmStepExternalCgroupV2Scope:
    """Monitor a fresh nested ``srun`` step containing only one trusted worker."""

    def __init__(
        self,
        outer_scope: Path,
        limits: NativeResourceLimits,
        *,
        startup_receipt: Path,
        final_receipt: Path,
        attach_gate: Path,
        startup_timeout_sec: float,
        proc_root: Path = Path("/proc"),
    ) -> None:
        self._outer_scope = outer_scope
        self._limits = limits
        self._startup_receipt = startup_receipt
        self._final_receipt = final_receipt
        self._attach_gate = attach_gate
        self._startup_timeout_sec = startup_timeout_sec
        self._proc_root = proc_root
        self._mount: Path | None = None
        self.path: Path | None = None
        self._controller_pid: int | None = None
        self._worker_pid: int | None = None
        self._supervisor_pid: int | None = None
        self._has_pids_accounting = False

    @property
    def worker_pid(self) -> int | None:
        return self._worker_pid

    def _membership_path(self, pid: int) -> Path:
        if self._mount is None:
            raise NativeResourceGuardError("Slurm-step cgroup mount is unavailable")
        relative = _process_cgroup_v2_path(pid, proc_root=self._proc_root)
        try:
            return (self._mount / relative.relative_to("/")).resolve(strict=True)
        except (OSError, ValueError) as exc:
            raise NativeResourceGuardError(
                "cannot resolve Slurm-step process membership"
            ) from exc

    def create(self) -> Path:
        try:
            outer = self._outer_scope.resolve(strict=True)
        except OSError as exc:
            raise NativeResourceGuardError("outer Slurm scope is unavailable") from exc
        containing = tuple(
            mount for mount in _cgroup2_mounts() if _is_beneath(outer, mount)
        )
        if not containing:
            raise NativeResourceGuardError("outer Slurm scope is not on cgroup v2")
        self._mount = max(containing, key=lambda item: len(item.parts))
        controller = os.getpid()
        if not _is_beneath(self._membership_path(controller), outer):
            raise NativeResourceGuardError("controller is outside the declared Slurm scope")
        self._controller_pid = controller
        # The nested step is created only after ``srun`` starts, so prepare can
        # validate only the outer allocation.  ``attach`` validates the fresh
        # child scope and its exact memory.max before releasing the worker.
        self.path = outer
        return outer

    @staticmethod
    def _positive(receipt: Mapping[str, str], key: str) -> int:
        try:
            value = int(receipt[key])
        except (KeyError, ValueError) as exc:
            raise NativeResourceGuardError(
                f"Slurm-step receipt {key} is invalid"
            ) from exc
        if value < 0:
            raise NativeResourceGuardError(f"Slurm-step receipt {key} is invalid")
        return value

    def attach(self, _srun_pid: int) -> None:
        if self._mount is None or self._controller_pid is None:
            raise NativeResourceGuardError("Slurm-step scope was not prepared")
        deadline = time.monotonic() + self._startup_timeout_sec
        while not self._startup_receipt.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self._startup_receipt.exists():
            raise NativeResourceGuardError("Slurm-step startup receipt timed out")
        receipt = _read_private_key_value_receipt(
            self._startup_receipt,
            expected_schema="autopcg-slurm-step-startup-v1",
        )
        expected_keys = {
            "schema",
            "supervisor_pid",
            "worker_pid",
            "scope",
            "memory_max",
        }
        if set(receipt) != expected_keys:
            raise NativeResourceGuardError("Slurm-step startup receipt keys drifted")
        supervisor_pid = self._positive(receipt, "supervisor_pid")
        worker_pid = self._positive(receipt, "worker_pid")
        if supervisor_pid <= 1 or worker_pid <= 1:
            raise NativeResourceGuardError("Slurm-step worker identity is invalid")
        raw_scope = Path(receipt["scope"])
        if not raw_scope.is_absolute():
            raise NativeResourceGuardError("Slurm-step scope path is not absolute")
        try:
            scope = raw_scope.resolve(strict=True)
        except OSError as exc:
            raise NativeResourceGuardError("Slurm-step scope is unavailable") from exc
        if not _is_beneath(scope, self._mount):
            raise NativeResourceGuardError("Slurm-step scope is outside cgroup v2")
        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id or f"job_{job_id}" not in scope.parts:
            raise NativeResourceGuardError("nested step is not in the controller job")
        controller_membership = self._membership_path(self._controller_pid)
        if _is_beneath(controller_membership, scope):
            raise NativeResourceGuardError(
                "controller must remain outside the experimental Slurm step"
            )
        if not _is_beneath(self._membership_path(supervisor_pid), scope) or not _is_beneath(
            self._membership_path(worker_pid), scope
        ):
            raise NativeResourceGuardError(
                "trusted worker did not enter the nested Slurm step"
            )
        enforced = _read_cgroup_limit(scope / "memory.max", label="step memory.max")
        if enforced != self._limits.memory_limit_bytes or self._positive(
            receipt, "memory_max"
        ) != self._limits.memory_limit_bytes:
            raise NativeResourceGuardError(
                "nested Slurm step memory.max must exactly match the contract"
            )
        required = (
            scope / "memory.current",
            scope / "memory.peak",
            scope / "memory.events",
        )
        if not all(path.is_file() for path in required):
            raise NativeResourceGuardError("nested Slurm step lacks memory evidence")
        pids_files = (scope / "pids.current", scope / "pids.events")
        pids_presence = tuple(path.is_file() for path in pids_files)
        if len(set(pids_presence)) != 1:
            raise NativeResourceGuardError("nested Slurm step has partial pids evidence")
        self._has_pids_accounting = all(pids_presence)
        self.path = scope
        self._supervisor_pid = supervisor_pid
        self._worker_pid = worker_pid
        try:
            gate_fd = os.open(self._attach_gate, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.write(gate_fd, b"L")
            finally:
                os.close(gate_fd)
        except OSError as exc:
            raise NativeResourceGuardError(
                "cannot release nested Slurm-step attach gate"
            ) from exc

    def _live_sample(self) -> tuple[int, int, int, dict[str, int]]:
        if self.path is None or self._worker_pid is None:
            raise NativeResourceGuardError("Slurm-step scope is not attached")
        current = _read_positive_int(
            self.path / "memory.current", label="step memory.current"
        )
        peak = _read_positive_int(self.path / "memory.peak", label="step memory.peak")
        try:
            events_text = (self.path / "memory.events").read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError) as exc:
            raise NativeResourceGuardError("cannot read step memory.events") from exc
        events = _parse_keyed_counters(events_text, label="step memory.events")
        if self._has_pids_accounting:
            pids = _read_positive_int(
                self.path / "pids.current", label="step pids.current"
            )
            try:
                pids_text = (self.path / "pids.events").read_text(encoding="ascii")
            except (OSError, UnicodeDecodeError) as exc:
                raise NativeResourceGuardError("cannot read step pids.events") from exc
            pids_events = _parse_keyed_counters(pids_text, label="step pids.events")
            events.update({f"pids_{key}": value for key, value in pids_events.items()})
        else:
            pids = len(
                _process_group_members(self._worker_pid, proc_root=self._proc_root)
            )
        if peak < current:
            raise NativeResourceGuardError("step memory.peak is below memory.current")
        return current, peak, pids, events

    def _final_sample(self) -> tuple[int, int, int, dict[str, int]]:
        deadline = time.monotonic() + self._startup_timeout_sec
        while not self._final_receipt.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        receipt = _read_private_key_value_receipt(
            self._final_receipt,
            expected_schema="autopcg-slurm-step-final-v1",
        )
        expected_keys = {
            "schema",
            "worker_pid",
            "returncode",
            "scope",
            "memory_max",
            "memory_current",
            "memory_peak",
            "process_count",
            "event_max",
            "event_oom",
            "event_oom_kill",
            "event_oom_group_kill",
            "event_pids_max",
        }
        if set(receipt) != expected_keys:
            raise NativeResourceGuardError("Slurm-step final receipt keys drifted")
        if self._positive(receipt, "worker_pid") != self._worker_pid:
            raise NativeResourceGuardError("Slurm-step final worker identity drifted")
        if self._positive(receipt, "memory_max") != self._limits.memory_limit_bytes:
            raise NativeResourceGuardError("Slurm-step final memory limit drifted")
        if Path(receipt["scope"]) != self.path:
            raise NativeResourceGuardError("Slurm-step final scope drifted")
        current = self._positive(receipt, "memory_current")
        peak = self._positive(receipt, "memory_peak")
        pids = self._positive(receipt, "process_count")
        events = {
            "max": self._positive(receipt, "event_max"),
            "oom": self._positive(receipt, "event_oom"),
            "oom_kill": self._positive(receipt, "event_oom_kill"),
            "oom_group_kill": self._positive(receipt, "event_oom_group_kill"),
            "pids_max": self._positive(receipt, "event_pids_max"),
        }
        if peak < current:
            raise NativeResourceGuardError("final step memory.peak is invalid")
        return current, peak, pids, events

    def sample(
        self, *, after_attached_process_exit: bool = False
    ) -> tuple[int, int, int, dict[str, int]]:
        return self._final_sample() if after_attached_process_exit else self._live_sample()

    def kill(self) -> bool:
        # Ask the in-step supervisor to kill only its trusted child.  The
        # supervisor remains alive long enough to seal memory.peak and event
        # counters into the final receipt; srun then exits normally without
        # threatening the outer evidence-writing allocation.
        if self._supervisor_pid is None:
            raise NativeResourceGuardError("Slurm-step supervisor is unavailable")
        try:
            os.kill(self._supervisor_pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise NativeResourceGuardError(
                "cannot request nested Slurm-step termination"
            ) from exc
        return True

    def close(self) -> None:
        self.path = None
        self._mount = None
        self._controller_pid = None
        self._worker_pid = None
        self._supervisor_pid = None


# The development-mode sampler reads process-group RSS from /proc on Linux and
# from ps on macOS; the evidence record names the source it used.
DEVELOPMENT_RSS_POLLING_METRIC = (
    "darwin_process_group_rss_polling"
    if sys.platform == "darwin"
    else "linux_process_group_rss_polling"
)


def _linux_process_group_members(
    process_group: int, *, proc_root: Path
) -> tuple[int, ...]:
    """Return observable members of a Linux process group.

    Scanning the process group is intentionally preferable to following
    ``/proc/.../children``. A native session may exit before one of its helper
    processes; that helper remains in the session's process group even after it
    is re-parented, so it must remain visible to the development sampler and to
    process-group cleanup.
    """

    if process_group <= 1:
        return ()
    members: list[int] = []
    try:
        entries = tuple(proc_root.iterdir())
    except OSError as exc:
        raise NativeResourceGuardError("cannot enumerate Linux processes") from exc
    for entry in entries:
        if not entry.name.isascii() or not entry.name.isdecimal():
            continue
        try:
            pid = int(entry.name)
            stat_text = (entry / "stat").read_text(encoding="ascii")
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        # Field 2 is parenthesized and may contain spaces or ')' characters.
        closing = stat_text.rfind(")")
        if closing < 0:
            continue
        tail = stat_text[closing + 1 :].split()
        # tail[0] is state (field 3), tail[1] ppid, tail[2] pgrp.
        if len(tail) < 3:
            continue
        try:
            pgrp = int(tail[2])
        except ValueError:
            continue
        if pgrp == process_group and pid > 0:
            members.append(pid)
    return tuple(sorted(members))


def _linux_process_rss(pid: int, *, proc_root: Path) -> int | None:
    try:
        lines = (proc_root / str(pid) / "status").read_text(
            encoding="ascii"
        ).splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    for line in lines:
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                return None
            try:
                kib = int(fields[1])
            except ValueError:
                return None
            return kib * 1024 if kib >= 0 else None
    return None


def _darwin_process_table() -> tuple[dict[int, int], dict[int, int]]:
    """Return ``(pid -> process group, pid -> RSS bytes)`` on macOS.

    macOS has no ``/proc``; ``ps`` is the supported interface for the same two
    facts the Linux path reads out of ``stat`` and ``status``.  One call covers
    every process so a sample stays a single observation of the system.
    """

    completed = subprocess.run(
        ["ps", "-A", "-o", "pid=,pgid=,rss="],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=30.0,
    )
    if completed.returncode != 0:
        raise NativeResourceGuardError("cannot enumerate macOS processes")
    groups: dict[int, int] = {}
    resident: dict[int, int] = {}
    for line in completed.stdout.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            pid, pgid, rss_kib = (int(field) for field in fields)
        except ValueError:
            continue
        if pid <= 0:
            continue
        groups[pid] = pgid
        # ps reports RSS in kibibytes; the Linux path also returns bytes.
        resident[pid] = rss_kib * 1024
    return groups, resident


def _process_group_members(process_group: int, *, proc_root: Path) -> tuple[int, ...]:
    if sys.platform != "darwin":
        return _linux_process_group_members(process_group, proc_root=proc_root)
    if process_group <= 1:
        return ()
    groups, _ = _darwin_process_table()
    return tuple(
        sorted(pid for pid, pgid in groups.items() if pgid == process_group)
    )


def _process_group_rss(
    process_group: int, *, proc_root: Path
) -> tuple[tuple[int, ...], list[int]]:
    """Return the group's members and their RSS from a single observation.

    Summing values read at different instants would report a memory total that
    no moment in time ever had, so both platforms take one snapshot per sample:
    Linux walks /proc once, and macOS reads the whole process table in one ps
    call rather than one per pid.
    """

    if sys.platform != "darwin":
        members = _linux_process_group_members(process_group, proc_root=proc_root)
        return members, [
            value
            for pid in members
            if (value := _linux_process_rss(pid, proc_root=proc_root)) is not None
        ]
    if process_group <= 1:
        return (), []
    groups, resident = _darwin_process_table()
    members = tuple(
        sorted(pid for pid, pgid in groups.items() if pgid == process_group)
    )
    return members, [
        value for pid in members if (value := resident.get(pid)) is not None
    ]


class NativeResourceGuard:
    """Attach to and monitor one native process group.

    Callers must launch the process with ``start_new_session=True``.  For formal
    mode they must also keep the child at its protocol's initial wait point until
    :meth:`attach` returns, so solver allocations cannot race cgroup placement.
    """

    def __init__(
        self,
        limits: NativeResourceLimits,
        *,
        formal: bool,
        cgroup_parent: Path | None = None,
        cgroup_scope_mode: str = "delegated",
        slurm_step_startup_receipt: Path | None = None,
        slurm_step_final_receipt: Path | None = None,
        slurm_step_attach_gate: Path | None = None,
        slurm_step_startup_timeout_sec: float = 60.0,
        proc_root: Path = Path("/proc"),
    ) -> None:
        if type(formal) is not bool:
            raise NativeResourceGuardError("formal must be boolean")
        if cgroup_scope_mode not in CGROUP_SCOPE_MODES:
            raise NativeResourceGuardError(
                "cgroup_scope_mode must be delegated, slurm_external, or "
                "slurm_step_external"
            )
        if not formal and cgroup_scope_mode != "delegated":
            raise NativeResourceGuardError(
                "an external cgroup scope is available only in formal mode"
            )
        if formal and cgroup_parent is None:
            raise NativeResourceGuardError(
                "formal resource evidence requires a cgroup-v2 parent or scope"
            )
        self.limits = limits
        self.formal = formal
        self._proc_root = proc_root
        if formal and cgroup_parent is not None:
            if cgroup_scope_mode == "delegated":
                self._cgroup: (
                    _CgroupV2Scope
                    | _SlurmExternalCgroupV2Scope
                    | _SlurmStepExternalCgroupV2Scope
                    | None
                ) = _CgroupV2Scope(cgroup_parent, limits)
            elif cgroup_scope_mode == "slurm_external":
                self._cgroup = _SlurmExternalCgroupV2Scope(
                    cgroup_parent,
                    limits,
                    proc_root=proc_root,
                )
            else:
                if (
                    slurm_step_startup_receipt is None
                    or slurm_step_final_receipt is None
                    or slurm_step_attach_gate is None
                ):
                    raise NativeResourceGuardError(
                        "slurm_step_external requires startup and final receipts"
                    )
                self._cgroup = _SlurmStepExternalCgroupV2Scope(
                    cgroup_parent,
                    limits,
                    startup_receipt=slurm_step_startup_receipt,
                    final_receipt=slurm_step_final_receipt,
                    attach_gate=slurm_step_attach_gate,
                    startup_timeout_sec=float(slurm_step_startup_timeout_sec),
                    proc_root=proc_root,
                )
        else:
            self._cgroup = None
        self._cgroup_scope_mode = cgroup_scope_mode
        self._pid: int | None = None
        self._started: float | None = None
        self._polling_peak = 0
        self._last_snapshot: NativeResourceSnapshot | None = None
        self._action_started: float | None = None
        self._action_limit_sec: float | None = None
        self._completed_action_wall_sec = 0.0

    @property
    def last_snapshot(self) -> NativeResourceSnapshot | None:
        return self._last_snapshot

    @property
    def attached_pid(self) -> int | None:
        return self._pid

    def begin_action(self, *, timeout_sec: float | None = None) -> None:
        """Begin one trusted action deadline inside the workload session."""

        if self._pid is None or self._started is None:
            raise NativeResourceGuardError("resource guard is not attached")
        if self._action_started is not None:
            raise NativeResourceGuardError("an action deadline is already active")
        limit = self.limits.action_time_limit_sec if timeout_sec is None else timeout_sec
        if limit is not None:
            if type(limit) not in {int, float}:
                raise NativeResourceGuardError("action timeout must be numeric or null")
            normalized = float(limit)
            if not math.isfinite(normalized) or normalized <= 0.0:
                raise NativeResourceGuardError(
                    "action timeout must be finite and positive"
                )
            self._action_limit_sec = normalized
        else:
            self._action_limit_sec = None
        self._action_started = time.monotonic()

    def end_action(self) -> None:
        if self._action_started is None:
            raise NativeResourceGuardError("there is no active action deadline")
        self._completed_action_wall_sec += max(
            0.0, time.monotonic() - self._action_started
        )
        self._action_started = None
        self._action_limit_sec = None

    def prepare(self) -> None:
        if self._cgroup is not None:
            self._cgroup.create()

    def attach(self, process: subprocess.Popen[Any]) -> None:
        if self._pid is not None:
            raise NativeResourceGuardError("resource guard is already attached")
        pid = int(process.pid)
        if pid <= 1:
            raise NativeResourceGuardError("native process PID is invalid")
        try:
            process_group = os.getpgid(pid)
        except OSError as exc:
            raise NativeResourceGuardError("native process disappeared before attach") from exc
        if process_group != pid:
            raise NativeResourceGuardError(
                "native process must be launched with start_new_session=True"
            )
        if self._cgroup is not None:
            self._cgroup.attach(pid)
        if isinstance(self._cgroup, _SlurmStepExternalCgroupV2Scope):
            if self._cgroup.worker_pid is None:
                raise NativeResourceGuardError("nested Slurm worker PID is unavailable")
            self._pid = self._cgroup.worker_pid
        else:
            self._pid = pid
        self._started = time.monotonic()

    def sample(
        self, *, after_attached_process_exit: bool = False
    ) -> NativeResourceSnapshot:
        if self._pid is None or self._started is None:
            raise NativeResourceGuardError("resource guard is not attached")
        elapsed = time.monotonic() - self._started
        action_elapsed = (
            None
            if self._action_started is None
            else time.monotonic() - self._action_started
        )
        workload_accounted = (
            elapsed
            if self.limits.workload_time_scope == "end_to_end"
            else self._completed_action_wall_sec + (action_elapsed or 0.0)
        )
        if self._cgroup is not None:
            if isinstance(
                self._cgroup,
                (_SlurmExternalCgroupV2Scope, _SlurmStepExternalCgroupV2Scope),
            ):
                current, peak, pids, events = self._cgroup.sample(
                    after_attached_process_exit=after_attached_process_exit
                )
            else:
                current, peak, pids, events = self._cgroup.sample()
            snapshot = NativeResourceSnapshot(
                measurement_source=(
                    "slurm_step_cgroup_v2_memory_peak"
                    if self._cgroup_scope_mode == "slurm_step_external"
                    else "slurm_cgroup_v2_memory_peak"
                    if self._cgroup_scope_mode == "slurm_external"
                    else "cgroup_v2_memory_peak"
                ),
                formal=True,
                current_memory_bytes=current,
                peak_memory_bytes=peak,
                process_count=pids,
                elapsed_wall_sec=elapsed,
                workload_accounted_sec=workload_accounted,
                action_elapsed_wall_sec=action_elapsed,
                memory_events=events,
            )
        else:
            pids_tuple, rss_values = _process_group_rss(
                self._pid, proc_root=self._proc_root
            )
            if not rss_values:
                raise NativeResourceGuardError(
                    "development process-tree RSS became unobservable"
                )
            current = sum(rss_values)
            self._polling_peak = max(self._polling_peak, current)
            snapshot = NativeResourceSnapshot(
                measurement_source=DEVELOPMENT_RSS_POLLING_METRIC,
                formal=False,
                current_memory_bytes=current,
                peak_memory_bytes=self._polling_peak,
                process_count=len(pids_tuple),
                elapsed_wall_sec=elapsed,
                workload_accounted_sec=workload_accounted,
                action_elapsed_wall_sec=action_elapsed,
                memory_events={},
            )
        self._last_snapshot = snapshot
        return snapshot

    def violation(
        self, snapshot: NativeResourceSnapshot
    ) -> NativeResourceViolation | None:
        if (
            self._action_limit_sec is not None
            and snapshot.action_elapsed_wall_sec is not None
            and snapshot.action_elapsed_wall_sec > self._action_limit_sec
        ):
            return NativeResourceViolation(
                "action_timeout",
                snapshot.action_elapsed_wall_sec,
                self._action_limit_sec,
            )
        if (
            self.limits.wall_time_limit_sec is not None
            and snapshot.workload_accounted_sec
            > float(self.limits.wall_time_limit_sec)
        ):
            return NativeResourceViolation(
                "workload_timeout",
                snapshot.workload_accounted_sec,
                float(self.limits.wall_time_limit_sec),
            )
        if snapshot.peak_memory_bytes > self.limits.memory_limit_bytes:
            return NativeResourceViolation(
                "memory_limit",
                snapshot.peak_memory_bytes,
                self.limits.memory_limit_bytes,
            )
        # In a cgroup, memory.max and pids.max prevent the corresponding
        # instantaneous counters from exceeding the configured value.  The
        # kernel event counters are therefore the authoritative evidence that
        # an allocation or task creation was refused at the boundary.
        if snapshot.formal and snapshot.memory_events.get("max", 0) > 0:
            return NativeResourceViolation(
                "memory_limit_event",
                snapshot.memory_events["max"],
                0,
            )
        if snapshot.process_count > self.limits.process_limit:
            return NativeResourceViolation(
                "process_limit", snapshot.process_count, self.limits.process_limit
            )
        if snapshot.formal and snapshot.memory_events.get("pids_max", 0) > 0:
            return NativeResourceViolation(
                "process_limit_event",
                snapshot.memory_events["pids_max"],
                0,
            )
        if snapshot.formal and (
            snapshot.memory_events.get("oom", 0) > 0
            or snapshot.memory_events.get("oom_kill", 0) > 0
            or snapshot.memory_events.get("oom_group_kill", 0) > 0
        ):
            return NativeResourceViolation(
                "memory_oom_event",
                max(
                    snapshot.memory_events.get("oom", 0),
                    snapshot.memory_events.get("oom_kill", 0),
                    snapshot.memory_events.get("oom_group_kill", 0),
                ),
                0,
            )
        return None

    def terminate(
        self, process: subprocess.Popen[Any], *, grace_sec: float = 0.5
    ) -> None:
        if self._cgroup_scope_mode != "slurm_step_external" and self._pid != process.pid:
            raise NativeResourceGuardError("attempted to terminate a different process")
        killed_by_cgroup = self._cgroup.kill() if self._cgroup is not None else False
        if not killed_by_cgroup:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        termination_grace = max(0.0, float(grace_sec))
        if self._cgroup_scope_mode == "slurm_step_external":
            # Give the in-step supervisor time to reap its worker, persist the
            # final cgroup receipt, and let srun report the task exit.  This is
            # bounded and occurs only after a contract violation.
            termination_grace = max(termination_grace, 5.0)
        deadline = time.monotonic() + termination_grace
        while time.monotonic() < deadline:
            process.poll()
            group_members = (
                ()
                if killed_by_cgroup
                else _process_group_members(
                    process.pid, proc_root=self._proc_root
                )
            )
            if process.poll() is not None and not group_members:
                break
            time.sleep(0.01)
        group_members = (
            ()
            if killed_by_cgroup
            else _process_group_members(process.pid, proc_root=self._proc_root)
        )
        if process.poll() is None or group_members:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired as exc:
            raise NativeResourceGuardError(
                "native process group did not terminate"
            ) from exc

    def close(self) -> None:
        if self._cgroup is not None:
            self._cgroup.close()

    def __enter__(self) -> NativeResourceGuard:
        self.prepare()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class NativeResourceWatchdog:
    """Continuously enforce one guard while protocol code blocks.

    Native library calls and framed pipe reads are synchronous. Keeping the
    sampler on a dedicated thread makes the kernel/process-group limit
    independent of whether the numerical thread is currently responsive.
    """

    def __init__(
        self,
        guard: NativeResourceGuard,
        process: subprocess.Popen[Any],
    ) -> None:
        self.guard = guard
        self.process = process
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._violation: NativeResourceViolation | None = None
        self._monitor_error: NativeResourceGuardError | None = None

    @property
    def violation(self) -> NativeResourceViolation | None:
        return self._violation

    @property
    def monitor_error(self) -> NativeResourceGuardError | None:
        return self._monitor_error

    def start(self) -> None:
        if self._thread is not None:
            raise NativeResourceGuardError("resource watchdog was already started")
        thread = threading.Thread(
            target=self._monitor,
            name=f"autopcg-resource-{self.process.pid}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _monitor(self) -> None:
        while not self._stop.is_set():
            if self.process.poll() is not None:
                return
            try:
                snapshot = self.guard.sample()
                violation = self.guard.violation(snapshot)
                if violation is not None:
                    self._violation = violation
                    self.guard.terminate(self.process)
                    return
            except NativeResourceGuardError as exc:
                # The process may exit cleanly between poll() and a /proc
                # sample.  Disappearance after an observed exit is normal,
                # whereas an unobservable live process remains fail-closed.
                try:
                    self.process.wait(
                        # ``/proc`` can stop exposing the process group just
                        # before Popen has observed/reaped a normal child
                        # exit.  Give that narrow exit transition a small,
                        # bounded grace period; an actually live but
                        # unobservable process still fails closed below.
                        timeout=max(
                            0.05,
                            float(self.guard.limits.poll_interval_sec),
                        )
                    )
                except subprocess.TimeoutExpired:
                    pass
                if self.process.poll() is not None:
                    return
                self._monitor_error = exc
                try:
                    self.guard.terminate(self.process)
                except NativeResourceGuardError:
                    pass
                return
            self._stop.wait(float(self.guard.limits.poll_interval_sec))

    def begin_action(self, *, timeout_sec: float | None = None) -> None:
        self.guard.begin_action(timeout_sec=timeout_sec)

    def end_action(self) -> None:
        self.guard.end_action()

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=2.0)
        if thread.is_alive():
            raise NativeResourceGuardError("resource watchdog did not stop")
        self._thread = None

    def raise_if_failed(self) -> None:
        if self._monitor_error is not None:
            raise self._monitor_error
        if self._violation is not None:
            violation = self._violation
            raise NativeResourceGuardError(
                "native resource limit exceeded: "
                f"{violation.kind} observed={violation.observed} "
                f"limit={violation.limit}"
            )

    def close(self) -> None:
        self.stop()
        self.guard.close()

    def __enter__(self) -> NativeResourceWatchdog:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def run_guarded_subprocess(
    command: Sequence[str],
    *,
    limits: NativeResourceLimits,
    formal: bool,
    cgroup_parent: Path | None,
    cgroup_scope_mode: str = "delegated",
    environment: Mapping[str, str] | None,
    stderr: BinaryIO,
    gate_option: str = "--start-gate-fd",
    on_spawn: Callable[[int], None] | None = None,
    pre_exec_launcher: Path | None = None,
    expected_pre_exec_launcher_sha256: str | None = None,
) -> GuardedSubprocessReceipt:
    """Run one gate-aware native command under continuous enforcement.

    The child receives a read-only pipe descriptor and must block on it before
    loading the matrix or initializing its solver runtime. The parent attaches
    the process to its cgroup/process-group monitor before releasing one byte.
    """

    if not command or any(type(item) is not str or not item for item in command):
        raise NativeResourceGuardError("native command must contain nonempty strings")
    if type(gate_option) is not str or not gate_option.startswith("--"):
        raise NativeResourceGuardError("gate_option must be a long command option")
    launcher_sha256: str | None = None
    launcher_fd = -1
    if pre_exec_launcher is None and expected_pre_exec_launcher_sha256 is not None:
        raise NativeResourceGuardError(
            "an expected launcher hash requires a pre-exec launcher"
        )
    if formal and (
        pre_exec_launcher is None or expected_pre_exec_launcher_sha256 is None
    ):
        raise NativeResourceGuardError(
            "formal resource evidence requires a hash-bound pre-exec launcher"
        )
    if expected_pre_exec_launcher_sha256 is not None and (
        type(expected_pre_exec_launcher_sha256) is not str
        or len(expected_pre_exec_launcher_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in expected_pre_exec_launcher_sha256
        )
    ):
        raise NativeResourceGuardError(
            "expected pre-exec launcher SHA-256 is invalid"
        )
    guard = NativeResourceGuard(
        limits,
        formal=formal,
        cgroup_parent=cgroup_parent,
        cgroup_scope_mode=cgroup_scope_mode,
    )
    if pre_exec_launcher is not None:
        launcher_fd, launcher_sha256 = _open_hash_bound_executable(
            pre_exec_launcher,
            label="pre-exec resource launcher",
            expected_sha256=expected_pre_exec_launcher_sha256,
        )
    process: subprocess.Popen[Any] | None = None
    watchdog: NativeResourceWatchdog | None = None
    gate_read = -1
    gate_write = -1
    launch_read = -1
    launch_write = -1
    started = time.monotonic()
    try:
        guard.prepare()
        gate_read, gate_write = os.pipe()
        target_command = [*command, gate_option, str(gate_read)]
        pass_descriptors = [gate_read]
        if pre_exec_launcher is None:
            full_command = target_command
        else:
            launch_read, launch_write = os.pipe()
            pass_descriptors.extend((launcher_fd, launch_read))
            full_command = [
                exec_path_for_descriptor(launcher_fd),
                "--launch-gate-fd",
                str(launch_read),
                "--",
                *target_command,
            ]
        process = subprocess.Popen(
            full_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            pass_fds=tuple(pass_descriptors),
            env=None if environment is None else dict(environment),
            start_new_session=True,
        )
        os.close(gate_read)
        gate_read = -1
        if launch_read >= 0:
            os.close(launch_read)
            launch_read = -1
        if launcher_fd >= 0:
            os.close(launcher_fd)
            launcher_fd = -1
        guard.attach(process)
        if on_spawn is not None:
            on_spawn(process.pid)
        guard.begin_action()
        # Establish a baseline synchronously before the trusted gate opens.  A
        # very short-lived child must still leave a resource receipt; relying
        # on thread scheduling alone could otherwise return ``None`` here.
        baseline = guard.sample()
        baseline_violation = guard.violation(baseline)
        if baseline_violation is not None:
            guard.terminate(process)
            return GuardedSubprocessReceipt(
                returncode=int(process.returncode),
                pid=int(process.pid),
                wall_time_sec=time.monotonic() - started,
                resource_snapshot=baseline,
                violation=baseline_violation,
                monitor_error=None,
                pre_exec_launcher_sha256=launcher_sha256,
            )
        watchdog = NativeResourceWatchdog(guard, process)
        watchdog.start()
        if launch_write >= 0:
            try:
                os.write(launch_write, b"L")
            except OSError as exc:
                raise NativeResourceGuardError(
                    "cannot release trusted pre-exec launch gate"
                ) from exc
            finally:
                os.close(launch_write)
                launch_write = -1
        try:
            os.write(gate_write, b"G")
        except OSError as exc:
            raise NativeResourceGuardError("cannot release trusted start gate") from exc
        finally:
            os.close(gate_write)
            gate_write = -1
        process.wait()
        watchdog.stop()
        # A cgroup retains memory.peak after its last process exits.  Sampling
        # here captures very short target processes even when the watchdog
        # thread never ran between exec and exit.  The /proc fallback cannot do
        # this and remains explicitly non-formal evidence.
        final_snapshot = guard.last_snapshot
        final_violation: NativeResourceViolation | None = None
        if formal:
            final_snapshot = guard.sample(after_attached_process_exit=True)
            # cgroup event counters and memory.peak survive process exit.  A
            # short-lived allocation/OOM/pids refusal can therefore become
            # visible only in this final synchronous sample, after the
            # watchdog has already stopped.
            final_violation = guard.violation(final_snapshot)
        return GuardedSubprocessReceipt(
            returncode=int(process.returncode),
            pid=int(process.pid),
            wall_time_sec=time.monotonic() - started,
            resource_snapshot=final_snapshot,
            violation=final_violation or watchdog.violation,
            monitor_error=(
                None if watchdog.monitor_error is None else str(watchdog.monitor_error)
            ),
            pre_exec_launcher_sha256=launcher_sha256,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise NativeResourceGuardError("cannot run guarded native process") from exc
    finally:
        for descriptor in (
            gate_read,
            gate_write,
            launch_read,
            launch_write,
            launcher_fd,
        ):
            if descriptor >= 0:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        if watchdog is not None:
            watchdog.stop()
        if process is not None and process.poll() is None:
            try:
                guard.terminate(process)
            except NativeResourceGuardError:
                pass
        guard.close()

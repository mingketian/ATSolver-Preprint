from __future__ import annotations

import os
from pathlib import Path
import signal

import pytest

from agentic_linear_solver import native_resource_guard as resource_guard
from agentic_linear_solver.native_resource_guard import (
    NativeResourceGuard,
    NativeResourceGuardError,
    NativeResourceLimits,
    NativeResourceSnapshot,
)
from agentic_solver.formal_protocol.native_execution import NativeDriverSettings


def _limits(memory_bytes: int = 512 * 1024 * 1024) -> NativeResourceLimits:
    return NativeResourceLimits(
        memory_limit_bytes=memory_bytes,
        wall_time_limit_sec=30.0,
    )


def _external_scope_fixture(
    tmp_path: Path,
    *,
    pid: int,
    memory_max: int,
) -> tuple[Path, Path, Path]:
    mount = tmp_path / "cgroup"
    scope = mount / "slurm" / "job_7" / "step_batch" / "user"
    membership = scope / "task_0"
    membership.mkdir(parents=True)
    (scope / "memory.max").write_text(f"{memory_max}\n", encoding="ascii")
    (scope / "memory.current").write_text("1048576\n", encoding="ascii")
    (scope / "memory.peak").write_text("2097152\n", encoding="ascii")
    (scope / "memory.events").write_text(
        "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n", encoding="ascii"
    )
    (scope / "pids.current").write_text("2\n", encoding="ascii")
    (scope / "pids.events").write_text("max 0\n", encoding="ascii")
    proc_root = tmp_path / "proc"
    process = proc_root / str(pid)
    process.mkdir(parents=True)
    (process / "cgroup").write_text(
        "0::/slurm/job_7/step_batch/user/task_0\n", encoding="ascii"
    )
    (process / "stat").write_text(
        f"{pid} (python) S 1 {pid}\n", encoding="ascii"
    )
    return mount, scope, proc_root


def test_slurm_external_scope_verifies_membership_and_reports_event_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    memory_max = 512 * 1024 * 1024
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=pid,
        memory_max=memory_max,
    )
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    monkeypatch.setattr(
        resource_guard,
        "_process_group_members",
        lambda process_group, *, proc_root: (process_group,),
    )
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(memory_max),
        proc_root=proc_root,
    )

    assert external.create() == scope
    external.attach(pid)
    (scope / "memory.events").write_text(
        "low 0\nhigh 0\nmax 2\noom 0\noom_kill 0\n", encoding="ascii"
    )
    (scope / "pids.events").write_text("max 1\n", encoding="ascii")

    current, peak, pids, events = external.sample()

    # The Slurm step contains both controller and worker, but the process
    # ceiling is measured over the isolated worker process group only.
    assert (current, peak, pids) == (1048576, 2097152, 1)
    assert events["max"] == 2
    assert events["pids_max"] == 1
    assert external.kill() is False
    external.close()


def test_slurm_external_scope_requires_exact_contract_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=pid,
        memory_max=768 * 1024 * 1024,
    )
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(),
        proc_root=proc_root,
    )

    with pytest.raises(
        NativeResourceGuardError,
        match="exactly match the workload contract",
    ):
        external.create()


def test_slurm_external_scope_falls_back_to_process_group_count_when_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    memory_max = 512 * 1024 * 1024
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=pid,
        memory_max=memory_max,
    )
    (scope / "pids.current").unlink()
    (scope / "pids.events").unlink()
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    monkeypatch.setattr(
        resource_guard,
        "_process_group_members",
        lambda process_group, *, proc_root: (process_group, process_group + 1),
    )
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(memory_max),
        proc_root=proc_root,
    )

    external.create()
    external.attach(pid)
    _, _, pids, events = external.sample()

    assert pids == 2
    assert not any(key.startswith("pids_") for key in events)


def test_slurm_external_scope_fails_if_memory_limit_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    memory_max = 512 * 1024 * 1024
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=pid,
        memory_max=memory_max,
    )
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(memory_max),
        proc_root=proc_root,
    )
    external.create()
    external.attach(pid)
    (scope / "memory.max").write_text(f"{memory_max // 2}\n", encoding="ascii")

    with pytest.raises(NativeResourceGuardError, match="changed during execution"):
        external.sample()


def test_slurm_external_scope_fails_if_worker_leaves_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = os.getpid()
    memory_max = 512 * 1024 * 1024
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=pid,
        memory_max=memory_max,
    )
    outside = mount / "slurm" / "job_8" / "step_batch" / "user" / "task_0"
    outside.mkdir(parents=True)
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(memory_max),
        proc_root=proc_root,
    )
    external.create()
    external.attach(pid)
    (proc_root / str(pid) / "cgroup").write_text(
        "0::/slurm/job_8/step_batch/user/task_0\n",
        encoding="ascii",
    )

    with pytest.raises(NativeResourceGuardError, match="left.*Slurm scope"):
        external.sample()


def test_slurm_external_scope_samples_peak_after_reaped_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller_pid = os.getpid()
    worker_pid = controller_pid + 100_000
    memory_max = 512 * 1024 * 1024
    mount, scope, proc_root = _external_scope_fixture(
        tmp_path,
        pid=controller_pid,
        memory_max=memory_max,
    )
    worker = proc_root / str(worker_pid)
    worker.mkdir(parents=True)
    (worker / "cgroup").write_text(
        "0::/slurm/job_7/step_batch/user/task_0\n", encoding="ascii"
    )
    monkeypatch.setattr(resource_guard, "_cgroup2_mounts", lambda: (mount,))
    monkeypatch.setattr(
        resource_guard,
        "_process_group_members",
        lambda process_group, *, proc_root: (),
    )
    external = resource_guard._SlurmExternalCgroupV2Scope(
        scope,
        _limits(memory_max),
        proc_root=proc_root,
    )
    external.create()
    external.attach(worker_pid)
    (worker / "cgroup").unlink()

    current, peak, pids, _events = external.sample(
        after_attached_process_exit=True
    )

    assert (current, peak, pids) == (1048576, 2097152, 0)
    with pytest.raises(
        NativeResourceGuardError,
        match="cannot inspect process cgroup membership",
    ):
        external.sample()


def test_formal_guard_treats_oom_group_kill_as_resource_violation() -> None:
    guard = NativeResourceGuard(_limits(), formal=False)
    snapshot = NativeResourceSnapshot(
        measurement_source="test_cgroup_v2_memory_peak",
        formal=True,
        current_memory_bytes=1,
        peak_memory_bytes=1,
        process_count=1,
        elapsed_wall_sec=0.1,
        workload_accounted_sec=0.1,
        action_elapsed_wall_sec=None,
        memory_events={
            "max": 0,
            "oom": 0,
            "oom_kill": 0,
            "oom_group_kill": 1,
        },
    )

    violation = guard.violation(snapshot)

    assert violation is not None
    assert violation.kind == "memory_oom_event"


def test_native_driver_settings_parse_explicit_slurm_scope_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = tmp_path / "launcher"
    launcher.write_bytes(b"launcher")
    launcher.chmod(0o700)
    scope = tmp_path / "scope"
    scope.mkdir()
    monkeypatch.setenv("ATSOLVER_NATIVE_RESOURCE_MODE", "formal")
    monkeypatch.setenv("ATSOLVER_NATIVE_CGROUP_SCOPE_MODE", "slurm_external")
    monkeypatch.setenv("ATSOLVER_NATIVE_CGROUP_PARENT", str(scope))
    monkeypatch.setenv("ATSOLVER_NATIVE_RESOURCE_LAUNCHER", str(launcher))

    settings = NativeDriverSettings.from_environment(tmp_path)

    assert settings.formal_resources is True
    assert settings.cgroup_scope_mode == "slurm_external"
    assert settings.cgroup_parent == scope


def test_native_driver_settings_parse_slurm_step_scope_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = tmp_path / "launcher"
    launcher.write_bytes(b"launcher")
    launcher.chmod(0o700)
    scope = tmp_path / "scope"
    scope.mkdir()
    monkeypatch.setenv("ATSOLVER_NATIVE_RESOURCE_MODE", "formal")
    monkeypatch.setenv(
        "ATSOLVER_NATIVE_CGROUP_SCOPE_MODE", "slurm_step_external"
    )
    monkeypatch.setenv("ATSOLVER_NATIVE_CGROUP_PARENT", str(scope))
    monkeypatch.setenv("ATSOLVER_NATIVE_RESOURCE_LAUNCHER", str(launcher))

    settings = NativeDriverSettings.from_environment(tmp_path)

    assert settings.formal_resources is True
    assert settings.cgroup_scope_mode == "slurm_step_external"
    assert settings.cgroup_parent == scope


def test_slurm_step_scope_kill_signals_only_its_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup = tmp_path / "startup.receipt"
    final = tmp_path / "final.receipt"
    gate = tmp_path / "attach.fifo"
    observed: list[tuple[int, int]] = []
    scope = resource_guard._SlurmStepExternalCgroupV2Scope(
        tmp_path,
        _limits(),
        startup_receipt=startup,
        final_receipt=final,
        attach_gate=gate,
        startup_timeout_sec=1.0,
    )
    scope._supervisor_pid = 4321
    monkeypatch.setattr(
        resource_guard.os,
        "kill",
        lambda pid, sig: observed.append((pid, sig)),
    )

    assert scope.kill() is True
    assert observed == [(4321, signal.SIGUSR1)]


def test_native_driver_settings_reject_external_scope_in_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATSOLVER_NATIVE_RESOURCE_MODE", "development")
    monkeypatch.setenv("ATSOLVER_NATIVE_CGROUP_SCOPE_MODE", "slurm_external")

    with pytest.raises(ValueError, match="requires formal resources"):
        NativeDriverSettings.from_environment(tmp_path)

"""Current-asset audits rerun without replacing any earlier report generation."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from test_rebuttal_delivery_all import delivery, write


@pytest.fixture
def audit_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(delivery.legacy, "report_once", lambda *args: pytest.fail("audit used cached report"))
    monkeypatch.setattr(delivery.legacy, "prompt_key", lambda *args: pytest.fail("audit requested key"))
    base = tmp_path / "results/teacher"
    matrix = tmp_path / "matrix.mtx"
    matrix.write_bytes(b"frozen input")
    calls = []

    def run(*args):
        calls.append(args)
        path = Path(args[-1])
        assert "--fetch" not in args and "--allow-live-api" not in args
        # The legacy public paths must all resolve into this same running generation.
        status = delivery.legacy.read(base / "audit/status.json")
        assert status["state"] == "running"
        assert (base / "audit/latest").resolve() == path.parent
        valid = matrix.read_bytes() == b"frozen input"
        write(path, {"verified": valid, "sha256": delivery.legacy.digest(matrix)})
        if not valid:
            raise subprocess.CalledProcessError(2, args)

    monkeypatch.setattr(delivery.legacy, "run", run)
    return base, matrix, calls, run


def test_every_invocation_rechecks_unchanged_assets_and_preserves_history(audit_fixture):
    base, _, calls, _ = audit_fixture
    assert delivery.main(["audit", "teacher"]) == 0
    old = (base / "audit/latest").resolve()
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    assert delivery.main(["audit", "teacher"]) == 0
    new = (base / "audit/latest").resolve()
    assert old != new and len(calls) == 4
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    assert set(before) == {"reproducibility.json", "task7_inputs.json", "status.json"}
    for name in before:
        assert (base / "audit" / name).resolve() == new / name


def test_changed_matrix_cannot_reuse_prior_success(audit_fixture):
    base, matrix, calls, _ = audit_fixture
    assert delivery.main(["audit", "teacher"]) == 0
    previous = (base / "audit/latest").resolve()
    old = (previous / "reproducibility.json").read_bytes()
    matrix.write_bytes(b"changed input")
    assert delivery.main(["audit", "teacher"]) == 2
    status = delivery.legacy.read(base / "audit/status.json")
    assert status["state"] == "failed"
    assert status["checks"]["reproducibility"]["exit_code"] == 2
    assert status["checks"]["task7_inputs"]["exit_code"] == 2
    assert delivery.legacy.read(base / "audit/reproducibility.json")["verified"] is False
    assert (previous / "reproducibility.json").read_bytes() == old
    assert len(calls) == 4


def test_old_cache_reports_are_archived_without_overwrite(audit_fixture):
    base, *_ = audit_fixture
    directory = base / "audit"
    directory.mkdir(parents=True)
    old = {"reproducibility.json": b'{"old_reproducibility": true}',
           "task7_inputs.json": b'{"old_task7": true}'}
    for name, payload in old.items():
        (directory / name).write_bytes(payload)
    marker = base / ".delivery_reports/reproducibility.json"
    write(marker, {"old_binding": "preserve"})
    old_marker = marker.read_bytes()
    assert delivery.main(["audit", "teacher"]) == 0
    archives = list((directory / "history").glob("legacy-*"))
    assert len(archives) == 1
    assert {p.name: p.read_bytes() for p in archives[0].iterdir()} == old
    assert marker.read_bytes() == old_marker


def test_zero_exit_without_report_is_failed_not_old_success(audit_fixture, monkeypatch):
    base, *_, run = audit_fixture
    assert delivery.main(["audit", "teacher"]) == 0
    def missing(*args):
        if args[1].endswith("check_rebuttal_reproducibility.py"):
            return
        run(*args)
    monkeypatch.setattr(delivery.legacy, "run", missing)
    assert delivery.main(["audit", "teacher"]) == 2
    assert not (base / "audit/reproducibility.json").exists()
    status = delivery.legacy.read(base / "audit/status.json")
    assert status["state"] == "failed"
    assert status["checks"]["reproducibility"]["error_type"] == "FileNotFoundError"


def test_interrupted_audit_does_not_leave_prior_success_current_and_lock_releases(audit_fixture, monkeypatch):
    base, *_, run = audit_fixture
    assert delivery.main(["audit", "teacher"]) == 0
    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(delivery.legacy, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        delivery.main(["audit", "teacher"])
    assert delivery.legacy.read(base / "audit/status.json")["state"] == "interrupted"
    assert not (base / "audit/reproducibility.json").exists()
    monkeypatch.setattr(delivery.legacy, "run", run)
    assert delivery.main(["audit", "teacher"]) == 0
    assert len(list((base / "audit/history").iterdir())) == 3


def test_concurrent_campaign_audit_is_rejected_before_new_generation(audit_fixture, monkeypatch):
    base, *_, run = audit_fixture
    def concurrent(*args):
        before = list((base / "audit/history").iterdir())
        with pytest.raises(ValueError, match="already running"):
            delivery.main(["audit", "teacher"])
        assert list((base / "audit/history").iterdir()) == before
        run(*args)
    monkeypatch.setattr(delivery.legacy, "run", concurrent)
    assert delivery.main(["audit", "teacher"]) == 0


def test_unmanaged_report_link_is_preserved(audit_fixture, tmp_path):
    base, *_ = audit_fixture
    target = tmp_path / "user-report.json"
    target.write_text("preserve")
    directory = base / "audit"
    directory.mkdir(parents=True)
    (directory / "reproducibility.json").symlink_to(target)
    with pytest.raises(ValueError, match="Unexpected audit link"):
        delivery.main(["audit", "teacher"])
    assert target.read_text() == "preserve"
    assert (directory / "reproducibility.json").resolve() == target

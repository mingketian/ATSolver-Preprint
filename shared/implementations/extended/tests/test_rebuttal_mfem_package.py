import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "mfem_package", Path(__file__).resolve().parents[1] / "scripts/package_rebuttal_mfem.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def fixture_inputs(tmp_path, monkeypatch):
    rows = []
    root = tmp_path / "inputs"
    for index in range(6):
        directory = root / f"example-c{index + 2}"
        directory.mkdir(parents=True)
        hashes = {}
        for filename, key in (("matrix.mtx", "matrix_sha256"), ("rhs.txt", "rhs_sha256"), ("metadata.json", "metadata_sha256")):
            content = f"fixture {index} {filename}\n".encode()
            (directory / filename).write_bytes(content)
            hashes[key] = hashlib.sha256(content).hexdigest()
        rows.append({"workload": {"case_specs": [{"generator": "mfem_assembly", "params": {
            "family": "example", "cells": index + 2, "expected_file_sha256s": hashes,
        }}]}})
    monkeypatch.setattr(module, "read_json", lambda _: {"workloads": rows})
    return root


def test_exact_files_create_portable_archive(tmp_path, monkeypatch):
    root = fixture_inputs(tmp_path, monkeypatch)
    report, archive = tmp_path / "report.json", tmp_path / "mfem.tar.gz"
    monkeypatch.setattr("sys.argv", ["package", "--root", str(root), "--report", str(report), "--archive", str(archive)])
    assert module.main() == 0
    assert json.loads(report.read_text())["ready"] is True
    with tarfile.open(archive) as payload:
        assert len(payload.getmembers()) == 18
        assert all(m.isfile() and m.uid == 0 and m.mtime == 0 for m in payload.getmembers())


def test_bad_bytes_are_not_rebound_or_packaged(tmp_path, monkeypatch):
    root = fixture_inputs(tmp_path, monkeypatch)
    (root / "example-c2/matrix.mtx").write_text("different matrix")
    archive = tmp_path / "mfem.tar.gz"
    monkeypatch.setattr("sys.argv", ["package", "--root", str(root), "--report", str(tmp_path / "report.json"), "--archive", str(archive)])
    assert module.main() == 2
    assert not archive.exists()


def test_refuses_existing_output(tmp_path, monkeypatch):
    root = fixture_inputs(tmp_path, monkeypatch)
    report = tmp_path / "report.json"
    report.write_text("preserve")
    monkeypatch.setattr("sys.argv", ["package", "--root", str(root), "--report", str(report)])
    with pytest.raises(ValueError, match="prior evidence"):
        module.main()
    assert report.read_text() == "preserve"

"""Clean-clone data/evidence delivery; tests never call a provider or solver."""
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


data = load_script("prepare_rebuttal_data")
exporter = load_script("export_rebuttal_evidence")
analysis = load_script("analyze_rebuttal_evidence")


def test_complete_primary_population_has_exact_source_hashes():
    specs = data.population()
    assert len(specs) == 35
    assert sum(s["generator"] == "matrix_market" for s in specs) == 29
    assert sum(s["generator"] == "mfem_assembly" for s in specs) == 6
    assert {s["params"]["rhs_seed"] for s in specs} == {7}


def test_readonly_empty_data_check_does_not_fetch_or_assemble(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("readonly check attempted acquisition")
    monkeypatch.setattr(data, "fetch_verified", forbidden)
    monkeypatch.setattr(data, "prepare_mfem_case", forbidden)
    report = data.prepare_data(root=tmp_path, mfem_root=tmp_path / "mfem")
    assert not report["ready"]
    assert report["verified_matrices"] == 0
    assert len(report["records"]) == 35
    assert not list(tmp_path.iterdir())


def test_default_mfem_root_is_checkout_not_caller_cwd(tmp_path, monkeypatch):
    checkout, unrelated = tmp_path / "checkout", tmp_path / "elsewhere"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    monkeypatch.delenv("ATSOLVER_MFEM_ROOT", raising=False)
    report = data.prepare_data(root=checkout)
    assert Path(report["active_mfem_root"]) == checkout / "data/matrices/advisor/mfem-4.8"
    for row in report["records"]:
        assert all(Path(item["path"]).is_relative_to(checkout) for item in row["files"])
    assert not (unrelated / "data").exists()


def test_absolute_mfem_override_matches_loader_contract(tmp_path, monkeypatch):
    custom = tmp_path / "custom-mfem"
    monkeypatch.setenv("ATSOLVER_MFEM_ROOT", str(custom))
    report = data.prepare_data(root=tmp_path / "checkout")
    assert report["active_mfem_root"] == str(custom)
    assert all(Path(item["path"]).is_relative_to(custom)
               for row in report["records"] if row["generator"] == "mfem_assembly"
               for item in row["files"])
    monkeypatch.setenv("ATSOLVER_MFEM_ROOT", "relative/cache")
    with pytest.raises(ValueError, match="must be an absolute path"):
        data.prepare_data(root=tmp_path / "checkout")


def test_shipped_archive_installs_into_custom_absolute_root(tmp_path, monkeypatch):
    custom = tmp_path / "mfem-environment-cache"
    checkout = tmp_path / "checkout"
    monkeypatch.setenv("ATSOLVER_MFEM_ROOT", str(custom))
    report = data.prepare_data(root=checkout, mfem_archive=data.DEFAULT_MFEM_ARCHIVE)
    assert report["verified_matrices"] == 6
    assert not report["ready"]  # All 29 SuiteSparse files remain absent, not skipped.
    assert all(row["ready"] for row in report["records"] if row["generator"] == "mfem_assembly")
    assert not (checkout / "data/matrices/advisor/mfem-4.8").exists()


def test_fetch_cli_selects_shipped_archive_by_default(tmp_path, monkeypatch):
    called = {}
    def prepare(**kwargs):
        called.update(kwargs)
        return {"verified_matrices": 0, "ready": False}
    monkeypatch.setattr(data, "prepare_data", prepare)
    assert data.main(["--fetch", "--report", str(tmp_path / "report.json")]) == 2
    assert called["mfem_archive"] == data.DEFAULT_MFEM_ARCHIVE
    assert called["fetch"] and not called["assemble_mfem"]


def test_install_requires_source_and_destination_hash(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"correct")
    expected = data.sha256(source)
    with pytest.raises(ValueError, match="Source SHA"):
        data.install_verified(source, target, "0" * 64)
    assert not target.exists()
    data.install_verified(source, target, expected)
    assert target.read_bytes() == b"correct"
    target.write_bytes(b"old cache")
    with pytest.raises(ValueError, match="Existing target"):
        data.install_verified(source, target, expected)
    assert target.read_bytes() == b"old cache"


def test_download_checks_bytes_before_install(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return "https://official.invalid/matrix.mat"
    calls = []
    def urlopen(request, timeout):
        calls.append(request.full_url)
        return Response(b"right" if len(calls) == 2 else b"wrong")
    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    target = tmp_path / "matrix.mat"
    data.fetch_verified(target, "Bai/rdb5000", hashlib.sha256(b"right").hexdigest())
    assert target.read_bytes() == b"right"
    assert len(calls) == 2
    assert len(list(tmp_path.iterdir())) == 1


def test_download_refuses_protocol_downgrade(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return "http://official.invalid/matrix.mat"
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *args, **kwargs: Response(b"correct"))
    with pytest.raises(ValueError, match="HTTPS-to-HTTP"):
        data.fetch_verified(tmp_path / "matrix.mat", "Bai/rdb5000", hashlib.sha256(b"correct").hexdigest())
    assert not list(tmp_path.iterdir())


def make_archive(tmp_path, *, bad_name=None, bad_data=False):
    archive = tmp_path / "mfem.tar.gz"
    contents = {"matrix.mtx": b"matrix", "rhs.txt": b"rhs", "metadata.json": b"metadata"}
    specs = [{"generator": "mfem_assembly", "params": {"family": "poisson3d", "cells": 20,
        "expected_file_sha256s": {data.MFEM_HASH_KEYS[name]: hashlib.sha256(value).hexdigest() for name, value in contents.items()}}}]
    with tarfile.open(archive, "w:gz") as bundle:
        for i, (name, value) in enumerate(contents.items()):
            member = tarfile.TarInfo(bad_name if bad_name and i == 0 else f"poisson3d-c20/{name}")
            payload = b"wrong" if bad_data and i == 0 else value
            member.size = len(payload)
            bundle.addfile(member, io.BytesIO(payload))
    archive.with_name(archive.name + ".sha256").write_text(data.sha256(archive) + "\n")
    return archive, specs


def test_archive_all_member_hashes_before_install(tmp_path):
    archive, specs = make_archive(tmp_path)
    target = tmp_path / "unpacked"
    data.install_mfem_archive(archive, target, specs)
    assert (target / "poisson3d-c20/matrix.mtx").read_bytes() == b"matrix"
    assert len(list(target.rglob("*.*"))) == 3


@pytest.mark.parametrize("name", ["../escape", "/absolute", "poisson3d-c20/../escape"])
def test_archive_rejects_traversal(tmp_path, name):
    archive, specs = make_archive(tmp_path, bad_name=name)
    with pytest.raises(ValueError, match="Unexpected/unsafe"):
        data.install_mfem_archive(archive, tmp_path / "unpacked", specs)
    assert not (tmp_path / "unpacked").exists()


def test_archive_rejects_wrong_member_hash(tmp_path):
    archive, specs = make_archive(tmp_path, bad_data=True)
    with pytest.raises(ValueError, match="differs from base plan"):
        data.install_mfem_archive(archive, tmp_path / "unpacked", specs)
    assert not (tmp_path / "unpacked").exists()


def test_archive_empty_checksum_is_explicit_error(tmp_path):
    archive, specs = make_archive(tmp_path)
    archive.with_name(archive.name + ".sha256").write_text("")
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        data.install_mfem_archive(archive, tmp_path / "unpacked", specs)


def test_archive_fills_partial_exact_cache_and_preserves_corrupt_cache(tmp_path):
    archive, specs = make_archive(tmp_path)
    target = tmp_path / "unpacked"
    existing = target / "poisson3d-c20/matrix.mtx"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"corrupt original")
    with pytest.raises(ValueError, match="Existing MFEM target differs"):
        data.install_mfem_archive(archive, target, specs)
    assert existing.read_bytes() == b"corrupt original"
    assert not (existing.parent / "rhs.txt").exists()
    existing.write_bytes(b"matrix")
    data.install_mfem_archive(archive, target, specs)
    assert existing.read_bytes() == b"matrix"
    assert (existing.parent / "rhs.txt").read_bytes() == b"rhs"


def test_shipped_mfem_archive_matches_all_original_plan_bytes():
    archive = ROOT / "data/rebuttal_evidence/mfem-4.8.tar.gz"
    expected_archive = archive.with_name(archive.name + ".sha256").read_text().split()[0]
    assert data.sha256(archive) == expected_archive
    expected = {
        f"{data.mfem_case_name(spec['params']['family'], spec['params']['cells'])}/{filename}": spec["params"]["expected_file_sha256s"][key]
        for spec in data.population() if spec["generator"] == "mfem_assembly"
        for filename, key in data.MFEM_HASH_KEYS.items()
    }
    observed = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            assert member.isfile() and member.name not in observed
            digest = hashlib.sha256()
            with bundle.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            observed[member.name] = digest.hexdigest()
    assert observed == expected
    assert len(observed) == 18


def test_extract_setting_drops_paths_prompts_and_credentials():
    source = {"task_id": "test", "provider": {"provider": "openai", "model_id": "frozen", "api_key": "SECRET"},
              "prompt": "PRIVATE", "workload": {"contract": {"rhs_count": 1, "regime": "S"},
              "case_specs": [{"case_id": "matrix", "generator": "matrix_market",
              "params": {"matrix_path": "/Users/private/file", "file_sha256": "0" * 64}}]}}
    result = exporter.project_setting(source)
    exporter.assert_public(result)
    serialized = json.dumps(result)
    assert "SECRET" not in serialized and "PRIVATE" not in serialized and "/Users/" not in serialized
    assert "file_sha256" in serialized


def test_shipped_bundle_has_real_complete_archive_counts():
    manifest = analysis.verify_bundle(analysis.DEFAULT_BUNDLE)
    counts = {row["file"]: row["rows"] for row in manifest["files"]}
    assert counts["e1_settings.jsonl"] == 210
    assert counts["e5_settings.jsonl"] == 84
    assert counts["e5_donor_probes.csv"] == 192
    assert counts["e5_donor_replays.csv"] == 870
    assert all(row["bytes"] < 50_000_000 for row in manifest["files"])


def test_public_cost_analysis_runs_without_private_paths(tmp_path):
    output = tmp_path / "reports"
    analysis.analyze_bundle(analysis.DEFAULT_BUNDLE, output)
    e1 = json.loads((output / "e1_input.json").read_text())
    e5 = json.loads((output / "e5_input.json").read_text())
    assert len(e1["break_even_pairs"]) == 105
    assert len(e5["break_even_pairs"]) == 42
    assert all(pair[side]["search_wall_time_sec"] is None for pair in e1["break_even_pairs"] for side in ("a", "b"))
    assert all(pair[side]["outcome"] == "accepted" for pair in e5["break_even_pairs"] for side in ("a", "b"))
    donor = json.loads((output / "e5_donor_report.json").read_text())
    assert donor["actual_recorded_numeric_execution_count"] == 1062
    assert donor["archive_recorded_lifecycle_sec"] == pytest.approx(3539.0266474537)
    assert donor["complete_bank_build_wall_time_sec"] is None
    assert donor["complete_bank_build_provider_cost_usd"] is None
    with pytest.raises(ValueError, match="Output exists"):
        analysis.analyze_bundle(analysis.DEFAULT_BUNDLE, output)

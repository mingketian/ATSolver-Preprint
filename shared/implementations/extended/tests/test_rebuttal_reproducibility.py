"""Task 6 distinguishes delivered analytical assets from historical replay."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rebuttal_reproducibility_audit", ROOT / "scripts/check_rebuttal_reproducibility.py")
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def stub_subchecks(monkeypatch):
    for name in ("inspect_package", "inspect_lock", "inspect_input_manifest", "inspect_historical_extracts"):
        monkeypatch.setattr(module, name, lambda root: {"verified": True})


def test_real_portable_extracts_pass_existing_importers_without_new_results():
    report = module.inspect_historical_extracts(ROOT)
    assert report["verified"]
    assert report["verified_extract_count"] == 11
    assert report["not_new_results"]
    assert len(report["validated_imports"]) == 6
    assert "not absent original private artifacts" in report["recipient_scope"]


def test_real_input_manifest_contains_all_35_bound_matrices():
    report = module.inspect_input_manifest(ROOT)
    assert report["verified"]
    assert report["matrix_count"] == 35
    assert report["suitesparse_count"] == 29
    assert report["mfem_count"] == 6
    assert report["bound_source_file_count"] == 47


def test_real_lock_pins_the_actual_optimizer():
    report = module.inspect_lock(ROOT)
    assert report["optimizer_versions"]["smac"] == ["2.4.0"]
    assert report["optimizer_versions"]["configspace"] == ["1.2.2"]
    assert report["optimizer_versions"]["scikit-learn"] == ["1.6.1"]


def test_missing_package_files_fail_without_creating_any(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "REQUIRED_FILES", ("missing.py", "missing.json"))
    report = module.inspect_package(tmp_path)
    assert not report["verified"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("filename,content", [("script.py", "def broken("), ("config.json", "{bad")])
def test_invalid_syntax_is_not_package_ready(tmp_path, monkeypatch, filename, content):
    monkeypatch.setattr(module, "REQUIRED_FILES", (filename,))
    (tmp_path / filename).write_text(content)
    report = module.inspect_package(tmp_path)
    assert not report["verified"] and report["files"][0]["error"]
    assert (tmp_path / filename).read_text() == content


def test_valid_shell_is_only_syntax_checked_and_not_executed(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "REQUIRED_FILES", ("script.sh",))
    marker = tmp_path / "must-not-exist"
    (tmp_path / "script.sh").write_text(f"#!/bin/bash\ntouch '{marker}'\n")
    assert module.inspect_package(tmp_path)["verified"]
    assert not marker.exists()


def test_checks_preserve_failure_information(tmp_path):
    def fail(path):
        raise ValueError("source changed")
    report = module.checked(fail, tmp_path)
    assert report == {"verified": False, "error": "ValueError: source changed"}


def test_current_ready_never_certifies_history_or_anonymity(tmp_path, monkeypatch):
    stub_subchecks(monkeypatch)
    report = module.audit(tmp_path)
    assert report["current_delivery_artifacts_verified"]
    assert report["materialized_primary_input_bytes"]["status"] == "not_checked"
    assert report["materialized_primary_input_bytes"]["verified"] is None
    assert not report["historical_reproduction"]["established"]
    assert not report["anonymous_reviewer_release"]["verified"]
    assert not report["teacher_execution_readiness"]["verified"]
    assert not report["full_historical_reproducibility_verified"]
    assert report["api_calls"] == report["numerical_experiments_run"] == 0
    assert "not verification of this working tree" in report["prior_ci_reference"]["scope"]


def test_materialized_input_check_never_acquires_data(tmp_path, monkeypatch):
    stub_subchecks(monkeypatch)
    import prepare_rebuttal_data as data
    calls = []
    def read_only_prepare(**kwargs):
        calls.append(kwargs)
        return {"ready": True, "verified_matrices": 35}
    monkeypatch.setattr(data, "prepare_data", read_only_prepare)
    report = module.audit(tmp_path, check_inputs=True)
    assert calls == [{"root": tmp_path, "fetch": False, "assemble_mfem": False}]
    assert report["materialized_primary_input_bytes"]["verified"]
    assert not report["full_historical_reproducibility_verified"]


def test_missing_input_data_does_not_invalidate_shipped_manifests(tmp_path, monkeypatch):
    stub_subchecks(monkeypatch)
    import prepare_rebuttal_data as data
    monkeypatch.setattr(data, "prepare_data", lambda **kwargs: {"ready": False, "verified_matrices": 0})
    report = module.audit(tmp_path, check_inputs=True)
    assert report["current_delivery_artifacts_verified"]
    assert not report["materialized_primary_input_bytes"]["verified"]


def test_changed_extract_blocks_current_artifact_verification(tmp_path, monkeypatch):
    stub_subchecks(monkeypatch)
    monkeypatch.setattr(module, "inspect_historical_extracts", lambda root: {"verified": False})
    assert not module.audit(tmp_path)["current_delivery_artifacts_verified"]


def test_historical_requirement_always_fails_closed(monkeypatch, capsys):
    stub_subchecks(monkeypatch)
    assert module.main(["--require-historical-reproduction"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert not report["full_historical_reproducibility_verified"]


def test_cli_missing_requested_inputs_fails(monkeypatch, capsys):
    stub_subchecks(monkeypatch)
    import prepare_rebuttal_data as data
    monkeypatch.setattr(data, "prepare_data", lambda **kwargs: {"ready": False})
    assert module.main(["--check-inputs", "--require-current-assets"]) == 2
    capsys.readouterr()


def test_report_overwrite_is_refused(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("unchanged")
    with pytest.raises(SystemExit):
        module.main(["--report", str(report)])
    assert report.read_text() == "unchanged"

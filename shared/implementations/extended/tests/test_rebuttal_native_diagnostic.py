"""Offline shape checks for the provider-free real-native CI diagnostic."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("native_diagnostic", ROOT / "scripts/check_rebuttal_native.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


@pytest.mark.parametrize("regime,k", [("S", 1), ("M", 2), ("M", 8), ("M", 32)])
def test_diagnostic_materializes_real_input_without_api(regime, k):
    workload = diagnostic.workload(regime, k)
    card = diagnostic.matched.prepare_input(
        {"horizon": workload.contract.proposal_budget,
         "study_kind": "m-presets" if regime == "M" else "s-parameters"},
        workload, evidence=False,
    )[0]
    assert card.rhs_count == k
    assert workload.contract.peak_memory_bytes == 2**30
    assert workload.contract.allow_direct == (regime == "M")
    if regime == "M":
        presets = diagnostic.legal_preset_proposals(card)
        assert {"gmres_none", "superlu_direct"} <= set(presets)


def test_native_diagnostic_source_never_enables_a_provider():
    source = (ROOT / "scripts/check_rebuttal_native.py").read_text()
    assert "enable_live_api_for_process" not in source
    assert "client_for" not in source
    assert "diagnostic_not_research_result" in source


@pytest.mark.parametrize("cap,violation,expected_error", [
    (0.001, "action_timeout", None),
    (30.0, "action_timeout", "did not receive"),
    (0.001, None, "was not enforced"),
    (0.001, "memory_limit", "was not enforced"),
])
def test_remaining_budget_diagnostic_requires_real_timeout_and_preserves_contract(
    tmp_path, monkeypatch, cap, violation, expected_error,
):
    captured = {}

    class Session:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, proposal):
            if violation is None:
                return SimpleNamespace(private_audit=self.failure_audit)
            raise diagnostic.TrustedWorkloadResourceError("test timeout")

        @property
        def failure_audit(self):
            return {"controller": {"effective_action_timeout_sec": cap,
                                   "violation": {"kind": violation} if violation else None}}

    monkeypatch.setattr(diagnostic, "TrustedWorkloadWorkerSession", Session)
    monkeypatch.setattr(diagnostic.NativeDriverSettings, "from_environment", lambda root: object())
    if expected_error:
        with pytest.raises(RuntimeError, match=expected_error):
            diagnostic.check_remaining_budget_guard(tmp_path)
        return
    result = diagnostic.check_remaining_budget_guard(tmp_path)
    assert captured["contract"].per_action_timeout_sec == 30.0
    assert captured["contract"].workload_deadline_sec == 60.0
    assert captured["remaining_workload_deadline_sec"] == 0.001
    assert result["public_contract_unchanged"] is True
    assert (tmp_path / "remaining_budget_guard.json").is_file()


@pytest.mark.parametrize("spd,expected", [(False, 10), (True, 16)])
def test_diagnostic_default_domains_include_spd_and_nonsymmetric_paths(spd, expected):
    workload = diagnostic.workload("M", 8)
    if spd:
        workload.case_specs = [diagnostic.BenchmarkCaseSpec(
            case_id="diagnostic-spd", generator="poisson_2d", params={"n": 8})]
    workload.contract.admissible_solvers = ["pcg", "gmres", "fgmres", "bicgstab", "direct"]
    workload.contract.admissible_preconditioners = ["none", "amg", "ilu", "fsai"]
    card = diagnostic.matched.prepare_input(
        {"horizon": 3, "study_kind": "m-defaults"}, workload, evidence=False)[0]
    presets = diagnostic.legal_default_proposals(card)
    assert len(presets) == expected
    assert ("pcg_fsai" in presets) == spd

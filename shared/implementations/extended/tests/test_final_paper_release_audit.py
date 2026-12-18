from __future__ import annotations

from tools.audit_final_paper_release import (
    _machine_path_findings,
    _secret_findings,
)


def test_release_audit_detects_machine_identity_but_not_relative_paths() -> None:
    assert _machine_path_findings('/Users/alice/project/result.json')
    assert _machine_path_findings('/home/bob/project/result.json')
    assert not _machine_path_findings('study/four_contributions_v3/result.json')
    assert not _machine_path_findings('https://sparse.tamu.edu/HB/bcsstk17')


def test_release_audit_detects_secret_values_but_not_environment_names() -> None:
    assert _secret_findings('AIza' + 'A' * 35)
    assert _secret_findings('sk-' + 'a' * 30)
    assert not _secret_findings('export GEMINI_API_KEY="<key>"')

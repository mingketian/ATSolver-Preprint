"""Cross-campaign checks use the real plan populations, without network/workers."""
from __future__ import annotations

from copy import deepcopy
import json

import pytest

from agentic_solver.cli import prepare_rebuttal_campaigns as cli
from agentic_solver.formal_protocol.manifest import canonical_sha256
from test_rq3_m_controls import _frozen_bundle


@pytest.fixture
def prepared(monkeypatch, tmp_path):
    monkeypatch.setattr(cli.six_slot, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    bundle = tmp_path / "control.json"
    bundle.write_text(_frozen_bundle().model_dump_json(), encoding="utf-8")
    for target, name in ((cli.six_slot, "native_binding"), (cli.matched, "native_binding"),
                         (cli.six_slot, "prepare_input"), (cli.matched, "prepare_input"),
                         (cli.six_slot, "client_for")):
        monkeypatch.setattr(target, name, lambda *a, **k: pytest.fail("Preparation must not invoke input/native/provider work"))
    return bundle, cli.prepare_campaigns(bundle)


def test_joint_preparation_uses_one_population_and_no_duplicate_m_campaign(prepared):
    _, (plans, summary) = prepared
    assert tuple(plans) == cli.CAMPAIGNS
    assert [summary["campaigns"][key]["searches"] for key in cli.CAMPAIGNS] == [175, 210, 70]
    assert summary["searches"] == 455
    assert summary["logical_llm_proposals_upper_bound"] == 1575
    assert summary["numerical_replays_upper_bound"] == 2730
    assert summary["campaigns"]["m_presets"]["arms"] == ["restricted_atsolver", "model_based"]
    assert all(plan["provider"] == plans["task01"]["provider"] for plan in plans.values())
    assert all(cli._population(plan) == cli._population(plans["task01"]) for plan in plans.values())
    assert summary["design_checks_passed"]
    assert not any(summary[key] for key in ("ready_for_formal_run", "inputs_checked", "native_environment_checked", "live_smoke_completed"))
    assert all(count["draft_sha256"] == canonical_sha256(plans[name]) for name, count in summary["campaigns"].items())


def test_cli_preserves_existing_directory_and_never_overwrites(monkeypatch, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "user.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    monkeypatch.setattr(cli, "prepare_campaigns", lambda *a, **k: pytest.fail("must refuse before preparation"))
    with pytest.raises(ValueError, match="already exists"):
        cli.main(["--output", str(output), "--control-bundle", "unused.json"])
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_cli_writes_only_drafts_and_completion_summary(prepared, tmp_path):
    bundle, _ = prepared
    output = tmp_path / "new"
    assert cli.main(["--output", str(output), "--control-bundle", str(bundle)]) == 0
    assert {path.name for path in output.iterdir()} == {
        "task01_draft.json", "m_presets_draft.json", "s_parameters_draft.json", "preparation_summary.json",
    }
    report = json.loads((output / "preparation_summary.json").read_text(encoding="utf-8"))
    for item in report["campaigns"].values():
        plan = json.loads((output / item["plan_file"]).read_text(encoding="utf-8"))
        assert plan["state"] == "draft"
        assert "protocol_sha256" not in plan
        assert item["draft_sha256"] == canonical_sha256(plan)


def test_missing_control_bundle_fails_without_outputs(tmp_path):
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="bundle"):
        cli.main(["--output", str(output), "--control-bundle", str(tmp_path / "missing.json")])
    assert not output.exists()


def test_bundled_control_is_the_unchanged_archived_development_artifact(monkeypatch):
    monkeypatch.setattr(cli.six_slot, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    plans, _ = cli.prepare_campaigns(cli.BUNDLED_CONTROL)
    assert plans["m_presets"]["control_bundle"]["artifact_sha256"] == (
        "f4ddd94141218bd06f6ca45b2c0cc591f01c01f4df276d8ab58b4df33d3869fc"
    )


def test_cross_campaign_provider_mismatch_is_not_silently_pooled(prepared, monkeypatch):
    bundle, (plans, _) = prepared
    monkeypatch.setattr(cli.six_slot, "prepare_plan", lambda args: deepcopy(plans["task01"]))
    def changed(args):
        plan = deepcopy(plans["m_presets" if args.study == "m-presets" else "s_parameters"])
        plan["provider"]["model_id"] += "-different"
        return plan
    monkeypatch.setattr(cli.matched, "prepare_plan", changed)
    with pytest.raises(ValueError, match="provider settings differ"):
        cli.prepare_campaigns(bundle)

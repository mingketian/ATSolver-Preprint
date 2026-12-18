from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from agentic_solver.cli.analyze_rebuttal_development import main
from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.rebuttal_cost_analysis import SCHEMA as COST_SCHEMA, source_file
from agentic_solver.formal_protocol.rebuttal_development_costs import (
    PHASES, SCHEMA, _seal, _validate_matched_bundle, analyze_development_reuse,
    audit_development_evidence, prepare_development_ledger,
)


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


@pytest.fixture
def assets(tmp_path):
    root = Path(__file__).resolve().parents[1]
    bundle = json.loads((root / "configs/rebuttal/rq3_m_control_bundle.json").read_text())
    hashes = ["1" * 64, "2" * 64]
    bundle["source_evidence_sha256"] = canonical_sha256(hashes)
    for model in bundle["action_models"]:
        model.update(development_observation_count=2, accepted_count=2, acceptance_rate=1.0)
    bundle.pop("artifact_sha256")
    bundle = seal_artifact(bundle)
    bundle_path = write(tmp_path / "bundle.json", bundle)
    rows = []
    for campaign in hashes:
        for model in bundle["action_models"]:
            rows.append({"campaign_sha256": campaign, "workload_sha256": "w" * 64,
                         "source_provenance_sha256s": bundle["source_provenance_sha256s"],
                         "action_id": model["action_id"], "applicable": True, "accepted": True,
                         "public_features": [1.0] * 9, "execution_count": 1,
                         "phases": {p: 1.0 for p in PHASES},
                         "probe_search_wall_time_sec": 5.0, "recorded_provider_cost_usd": 0.0})
    evidence = _seal({"schema_version": SCHEMA, "source_split": "development",
                      "bundle_artifact_sha256": bundle["artifact_sha256"],
                      **{k: bundle[k] for k in ("source_plan_sha256", "source_evidence_sha256", "source_population_sha256")},
                      "source_campaign_files": [{"canonical_campaign_sha256": h, "file_sha256": h} for h in hashes],
                      "campaign_count": 2, "workload_count": 1, "repetitions": 2, "records": rows})
    evidence_path = write(tmp_path / "evidence.json", evidence)
    def arm(search, deploy, name):
        return {"arm": name, "outcome": "accepted", "search_wall_time_sec": search,
                "search_scope": "input-inclusive complete online search", "provider_cost_usd": 0.0,
                "timing": {"evidence": "independent_replay", "rhs_count": 2,
                           "fresh_verified_deployment_time_sec": deploy}}
    matched = {"schema_version": COST_SCHEMA, "provenance": {"kind": "synthetic_fixture", "source_files": []},
               "native_binding": {"environment_fingerprint_sha256": "a" * 64, "machine": "synthetic-test-only"},
               "study_kind": "m-presets", "rhs_count": 2, "arm_a": "atsolver_restricted", "arm_b": "model_based",
               "break_even_pairs": [{"pair_id": f"p{i}", "matrix_id": f"m{i}",
                                     "a": arm(2, 1, "atsolver_restricted"), "b": arm(5, 2, "model_based")}
                                    for i in range(2)]}
    matched_path = write(tmp_path / "matched.json", matched)
    return bundle_path, evidence_path, matched_path


def reseal(document):
    return _seal({k: v for k, v in document.items() if k != "export_sha256"})


def test_counts_and_costs_remain_distinct(assets):
    bundle, evidence, _ = assets
    result = audit_development_evidence(json.loads(evidence.read_text()), bundle)
    assert result["assigned_probe_slots"] == result["applicable_observations"] == 10
    assert result["all_assigned_recorded_costs"]["probe_search_wall_time_sec"]["complete_total"] == 50
    assert result["all_assigned_recorded_costs"]["setup_time_sec"]["complete_total"] == 10
    assert result["complete_development_wall_time_sec"] is None
    assert result["historical_fit_wall_time_sec"] is None
    assert result["complete_development_provider_cost_usd"] is None


@pytest.mark.parametrize("change", ["tamper", "duplicate", "count", "unbound", "negative", "nonboolean", "missing_action", "evidence", "feature", "provenance", "workload", "dimension"])
def test_rejects_corrupt_development_export(assets, change):
    bundle, evidence, _ = assets
    data = json.loads(evidence.read_text())
    if change == "tamper":
        data["records"][0]["probe_search_wall_time_sec"] = 9
    elif change == "duplicate":
        data["records"].append(deepcopy(data["records"][0]))
    elif change == "count":
        data["records"][0]["accepted"] = False
    elif change == "unbound":
        data["records"][0]["campaign_sha256"] = "3" * 64
    elif change == "negative":
        data["records"][0]["phases"]["solve_time_sec"] = -1
    elif change == "nonboolean":
        data["records"][0]["accepted"] = 1
    elif change == "missing_action":
        data["records"].pop()
    elif change == "evidence":
        data["source_campaign_files"][0]["canonical_campaign_sha256"] = "3" * 64
    elif change == "feature":
        data["records"][0]["public_features"][0] = "bad"
    elif change == "provenance":
        data["records"][0]["source_provenance_sha256s"] = ["f" * 64]
    elif change == "workload":
        data["records"][0]["workload_sha256"] = "different"
    else:
        data["repetitions"] = 0
    if change != "tamper":
        data = reseal(data)
    with pytest.raises(ValueError):
        audit_development_evidence(data, bundle)


def test_missing_phase_is_not_zero(assets):
    bundle, evidence, _ = assets
    data = json.loads(evidence.read_text())
    data["records"][0]["phases"]["setup_time_sec"] = None
    result = audit_development_evidence(reseal(data), bundle)
    costs = result["all_assigned_recorded_costs"]["setup_time_sec"]
    assert costs == {"assigned_count": 10, "known_count": 9, "observed_subtotal": 9, "complete_total": None}


def test_template_has_no_assumed_zero(assets):
    bundle, evidence, matched = assets
    ledger = prepare_development_ledger(matched, evidence, bundle)
    assert ledger["target_order_authority"] is None
    assert ledger["target_order"] == ["p0", "p1"]
    assert ledger["a"]["complete_build_wall_time_sec"] is None
    assert ledger["b"]["complete_build_provider_cost_usd"] is None
    assert ledger["wall_time_scenario"] == "unknown_environment"
    assert ledger["a"]["build_environment"]["native_binding"] is None


def ledger_for(assets, *, build_a=None, build_b=None):
    bundle, evidence, matched = assets
    ledger = prepare_development_ledger(matched, evidence, bundle)
    ledger["target_order_authority"] = "Synthetic fixed test order, not research results"
    ledger["wall_time_scenario"] = "same_environment"
    for label, amount in (("a", build_a), ("b", build_b)):
        ledger[label]["complete_build_wall_time_sec"] = amount
        if amount is not None:
            proof = matched.parent / (label + "-timer.json")
            write(proof, {"wall_time_sec": amount, "scope": "synthetic complete preparation"})
            ledger[label]["evidence"] = [{"path": proof.name, "sha256": hashlib.sha256(proof.read_bytes()).hexdigest(),
                                           "scope": "synthetic fixture complete preparation incl fitting"}]
            environment = matched.parent / (label + "-environment.json")
            write(environment, {"native_binding": ledger["service_environment"]})
            ledger[label]["build_environment"] = {
                "native_binding": ledger["service_environment"], "description": "synthetic fixture environment",
                "source": {"path": environment.name, "sha256": hashlib.sha256(environment.read_bytes()).hexdigest(),
                           "scope": "synthetic fixture native environment"}}
    path = write(matched.parent / "ledger.json", ledger)
    return ledger, path


def test_development_charged_once_not_per_target(assets):
    bundle, evidence, matched = assets
    _, path = ledger_for(assets, build_a=0, build_b=10)
    report = analyze_development_reuse(matched, path, evidence, bundle)
    records = report["development_reuse"]["records"]
    assert records[1]["wall_time_sec"]["a"]["from_zero_cumulative"] == 6
    assert records[1]["wall_time_sec"]["b"]["from_zero_cumulative"] == 24
    assert report["all_assigned_outcome_cells"]["both_accepted"] == 2
    assert records[1]["provider_cost_usd"]["b"]["from_zero_cumulative"] is None


def test_pending_development_keeps_existing_marginal(assets):
    bundle, evidence, matched = assets
    _, path = ledger_for(assets)
    report = analyze_development_reuse(matched, path, evidence, bundle)
    row = report["development_reuse"]["records"][-1]["wall_time_sec"]
    assert row["a"]["existing_bank_cumulative"]["complete_total"] == 6
    assert row["a"]["from_zero_cumulative"] is None


@pytest.mark.parametrize("change", ["zero_without_evidence", "bad_evidence_hash", "absolute_path", "drop_target", "repeat_target", "wrong_arm", "missing_order", "unbound_input"])
def test_reuse_rejects_unbound_or_incomplete_accounting(assets, change):
    bundle, evidence, matched = assets
    ledger, path = ledger_for(assets, build_a=0, build_b=10)
    if change == "zero_without_evidence":
        ledger["a"]["evidence"] = []
    elif change == "bad_evidence_hash":
        ledger["a"]["evidence"][0]["sha256"] = "0" * 64
    elif change == "absolute_path":
        ledger["a"]["evidence"][0]["path"] = "/secret"
    elif change == "drop_target":
        ledger["target_order"].pop()
    elif change == "repeat_target":
        ledger["target_order"] = ["p0", "p0"]
    elif change == "wrong_arm":
        ledger["arm_a"] = "smac"
    elif change == "missing_order":
        ledger["target_order_authority"] = None
    else:
        ledger["matched_input_sha256"] = "0" * 64
    write(path, ledger)
    with pytest.raises(ValueError):
        analyze_development_reuse(matched, path, evidence, bundle)


def test_failures_not_removed_from_service_cost(assets):
    bundle, evidence, matched = assets
    document = json.loads(matched.read_text())
    document["break_even_pairs"][0]["b"]["outcome"] = "failed"
    write(matched, document)
    _, path = ledger_for(assets, build_a=0, build_b=10)
    report = analyze_development_reuse(matched, path, evidence, bundle)
    assert report["all_assigned_outcome_cells"]["a_only"] == 1
    assert report["development_reuse"]["assigned_targets"] == 2
    assert report["development_reuse"]["records"][-1]["wall_time_sec"]["b"]["from_zero_cumulative"] is None


def test_cli_read_only_and_no_overwrite(assets, tmp_path):
    bundle, evidence, _ = assets
    output = tmp_path / "audit.json"
    assert main(["audit", "--evidence", str(evidence), "--bundle", str(bundle), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["applicable_observations"] == 10
    with pytest.raises(FileExistsError):
        main(["audit", "--evidence", str(evidence), "--bundle", str(bundle), "--output", str(output)])


def test_measured_run_requires_source_bound_same_bundle(assets, tmp_path):
    bundle, _, _ = assets
    value = json.loads(bundle.read_text())
    manifest = write(tmp_path / "manifest.json", {"control_bundle": value, "workloads": []})
    document = {"provenance": {"kind": "measured_records", "source_files": [source_file(manifest)]}}
    _validate_matched_bundle(document, value["artifact_sha256"])
    with pytest.raises(ValueError, match="different"):
        _validate_matched_bundle(document, "0" * 64)
    document["provenance"]["source_files"] = []
    with pytest.raises(ValueError, match="one source-bound"):
        _validate_matched_bundle(document, value["artifact_sha256"])


def test_development_cannot_overlap_new_targets(assets, tmp_path):
    bundle, _, _ = assets
    value = json.loads(bundle.read_text())
    manifest = write(tmp_path / "manifest.json", {"control_bundle": value,
                     "workloads": [{"provenance_sha256s": value["source_provenance_sha256s"]}]})
    document = {"provenance": {"kind": "measured_records", "source_files": [source_file(manifest)]}}
    with pytest.raises(ValueError, match="overlap"):
        _validate_matched_bundle(document, value["artifact_sha256"])


def test_same_environment_cannot_silently_mix_historical_machine(assets):
    bundle, evidence, matched = assets
    ledger, path = ledger_for(assets, build_a=0, build_b=10)
    other = {"environment_fingerprint_sha256": "b" * 64, "machine": "other-synthetic-machine"}
    proof = matched.parent / "b-environment.json"
    write(proof, {"native_binding": other})
    ledger["b"]["build_environment"]["native_binding"] = other
    ledger["b"]["build_environment"]["source"]["sha256"] = hashlib.sha256(proof.read_bytes()).hexdigest()
    write(path, ledger)
    with pytest.raises(ValueError, match="same_environment"):
        analyze_development_reuse(matched, path, evidence, bundle)


def test_explicit_heterogeneous_historical_ledger_is_labeled(assets):
    bundle, evidence, matched = assets
    ledger, path = ledger_for(assets, build_a=0, build_b=10)
    other = {"environment_fingerprint_sha256": "b" * 64, "machine": "other-synthetic-machine"}
    proof = matched.parent / "b-environment.json"
    write(proof, {"native_binding": other})
    ledger["b"]["build_environment"]["native_binding"] = other
    ledger["b"]["build_environment"]["source"]["sha256"] = hashlib.sha256(proof.read_bytes()).hexdigest()
    ledger["wall_time_scenario"] = "heterogeneous_historical"
    ledger["wall_time_scenario_description"] = "Synthetic old machine build plus actual new machine service; expenditure only"
    write(path, ledger)
    report = analyze_development_reuse(matched, path, evidence, bundle)
    assert "not a same-machine" in report["environment_accounting"]["interpretation"]
    assert report["development_reuse"]["records"][-1]["wall_time_sec"]["b"]["from_zero_cumulative"] == 24


@pytest.mark.parametrize("scenario", ["unknown_environment", "heterogeneous_historical"])
def test_unknown_build_environment_blocks_wall_not_dollars(assets, scenario):
    bundle, evidence, matched = assets
    ledger, path = ledger_for(assets, build_a=0, build_b=10)
    ledger["wall_time_scenario"] = scenario
    ledger["wall_time_scenario_description"] = "Synthetic historical expenditure; missing original machine evidence"
    for label in ("a", "b"):
        ledger[label]["build_environment"] = {"native_binding": None, "description": None, "source": None}
        ledger[label]["complete_build_provider_cost_usd"] = 5.0
    write(path, ledger)
    report = analyze_development_reuse(matched, path, evidence, bundle)
    final = report["development_reuse"]["records"][-1]
    assert final["wall_time_sec"]["a"]["from_zero_cumulative"] is None
    assert final["wall_time_sec"]["b"]["from_zero_cumulative"] is None
    assert final["provider_cost_usd"]["b"]["from_zero_cumulative"] == 5.0


@pytest.mark.parametrize("change", ["missing_scenario", "missing_scope", "changed_service", "missing_env_source", "env_source_mismatch", "unknown_same_environment"])
def test_environment_evidence_is_mandatory_and_source_bound(assets, change):
    bundle, evidence, matched = assets
    ledger, path = ledger_for(assets, build_a=0, build_b=10)
    if change == "missing_scenario":
        ledger.pop("wall_time_scenario")
    elif change == "missing_scope":
        ledger["wall_time_scenario"] = "heterogeneous_historical"
    elif change == "changed_service":
        ledger["service_environment"] = {"environment_fingerprint_sha256": "b" * 64}
    elif change == "missing_env_source":
        ledger["b"]["build_environment"]["source"] = None
    elif change == "env_source_mismatch":
        ledger["b"]["build_environment"]["native_binding"] = {"environment_fingerprint_sha256": "b" * 64}
    else:
        ledger["b"]["build_environment"] = {"native_binding": None}
    write(path, ledger)
    with pytest.raises(ValueError):
        analyze_development_reuse(matched, path, evidence, bundle)

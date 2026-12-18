"""Offline tests using the actual 35-matrix M protocol, never live requests."""

from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_matched as cli
from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.rebuttal_matched_analysis import analyze_matched
from agentic_solver.formal_protocol.rebuttal_portfolio import portfolio_sha256
from agentic_solver.formal_protocol.schemas import FormalWorkload
from test_rebuttal_matched_runtime import m_workload
from test_rq3_m_controls import _frozen_bundle


@pytest.fixture
def m_plan(monkeypatch, tmp_path):
    # Freeze the source-check fixture, not the production source checker.
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    bundle_path = tmp_path / "development-bundle.json"
    bundle_path.write_text(_frozen_bundle().model_dump_json(), encoding="utf-8")
    return cli.prepare_plan(SimpleNamespace(
        study="m-presets", repetitions=1, provider_config=None, control_bundle=bundle_path,
    ))


def _bind_frozen(monkeypatch, plan):
    binding = {"environment_fingerprint_sha256": "a" * 64, "logical_cpu_count": 2}
    monkeypatch.setattr(cli, "native_binding", lambda _: binding)

    def inputs(value):
        return {"ready": True, "failures": {}, "inputs": {
            w["workload_id"]: {"rhs_sha256s": [str(i) for i in range(w["contract"]["rhs_count"])]}
            for w in value["workloads"]
        }}

    monkeypatch.setattr(cli, "check_inputs", inputs)
    return cli.freeze_plan(plan)


def test_actual_m_grid_defaults_to_required_pair_only(m_plan):
    tasks = cli.task_order(m_plan, "formal")
    assert len(m_plan["workloads"]) == 105
    assert len(tasks) == 210
    assert m_plan["arms"] == ["restricted_atsolver", "model_based"]
    assert {arm for _, _, arm in tasks} == set(cli.M_ARMS)
    with pytest.raises(ValueError, match="declared"):
        cli.selected_tasks(m_plan, "formal", ["smac", "random"])
    assert m_plan["repetitions"] == [0]
    assert m_plan["replay"] == {"warmups": 1, "measured_repetitions": 5}


def test_explicit_optional_m_controls_share_assignments(m_plan):
    m_plan["arms"] = cli.M_ARMS + cli.M_OPTIONAL_ARMS
    cli.validate_plan(m_plan)
    tasks = cli.task_order(m_plan, "formal")
    assert len(tasks) == 420
    first = cli.selected_tasks(m_plan, "formal", ["restricted_atsolver", "model_based"])
    second = cli.selected_tasks(m_plan, "formal", ["smac", "random"])
    assert len(first) == len(second) == 210
    identify = lambda t: (t[0]["workload_id"], t[1], t[2])
    assert set(map(identify, first)).isdisjoint(map(identify, second))
    assert set(map(identify, first + second)) == set(map(identify, tasks))
    assert m_plan["repetitions"] == [0]
    assert m_plan["replay"] == {"warmups": 1, "measured_repetitions": 5}


@pytest.mark.parametrize("optional", [["smac"], ["random"], ["smac", "random"]])
def test_prepare_cli_can_assign_optional_controls_before_freeze(monkeypatch, tmp_path, optional):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    path = tmp_path / "expanded-plan.json"
    assert cli.main([
        "prepare", "--study", "m-presets", "--output", str(path),
        "--arms", *cli.M_ARMS, *optional,
    ]) == 0
    plan = cli.base.read_json(path)
    assert plan["arms"] == cli.M_ARMS + optional
    assert len(cli.task_order(plan, "formal")) == 105 * (2 + len(optional))
    report = analyze_matched(dict(plan, run_kind="formal", protocol_sha256="a" * 64),
                             [], [], bootstrap_samples=0)
    assert report["expected_tasks"] == 105 * (2 + len(optional))
    for group in report["by_rhs_count"].values():
        assert set(group["contrasts"]) == {
            "restricted_atsolver_vs_" + arm for arm in ["model_based", *optional]}


@pytest.mark.parametrize("arms", [
    [], ["restricted_atsolver"], ["model_based"], ["smac", "random"],
    ["model_based", "restricted_atsolver"],
    ["restricted_atsolver", "model_based", "smac", "smac"],
    ["restricted_atsolver", "model_based", "random", "smac"],
    ["restricted_atsolver", "model_based", "unknown"],
])
def test_prepare_and_analysis_reject_incomplete_or_reordered_m_comparison(m_plan, arms):
    plan = deepcopy(m_plan)
    plan["arms"] = arms
    with pytest.raises(ValueError, match="Assigned arms"):
        cli.validate_plan(plan)
    with pytest.raises(ValueError, match="Assigned arms"):
        analyze_matched(dict(plan, run_kind="formal"), [], [], bootstrap_samples=0)


def test_optional_control_cannot_be_added_after_freeze(monkeypatch, m_plan):
    frozen = _bind_frozen(monkeypatch, m_plan)
    frozen["arms"].append("smac")
    with pytest.raises(ValueError, match="frozen"):
        cli.validate_plan(frozen, frozen=True)


def test_non_m_studies_cannot_drop_the_comparator():
    for study in ("s-parameters", "m-defaults"):
        with pytest.raises(ValueError, match="Assigned arms"):
            cli.validate_study_arms(study, cli.study_arms(study)[:1])


@pytest.mark.parametrize("repetitions", [0, 2, 3, True, False, 1.0, "1", None])
def test_prepare_rejects_any_other_search_repetition_count(repetitions):
    with pytest.raises(ValueError, match="repetitions"):
        cli.prepare_plan(SimpleNamespace(repetitions=repetitions))


@pytest.mark.parametrize("repetitions", [[], [1], [0, 1, 2], [0, 0], [False], [0.0], None])
def test_validate_and_analysis_reject_any_other_repetition_plan(m_plan, repetitions):
    plan = deepcopy(m_plan)
    plan["repetitions"] = repetitions
    with pytest.raises(ValueError, match="repetitions"):
        cli.validate_plan(plan)
    with pytest.raises(ValueError, match="repetitions"):
        analyze_matched(plan, [], [], bootstrap_samples=0)


def test_cli_rejects_three_search_repetitions_without_writing(tmp_path):
    path = tmp_path / "plan.json"
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--study", "m-presets", "--repetitions", "3", "--output", str(path)])
    assert not path.exists()


def test_smoke_uses_same_matrix_at_all_three_k_not_one_arbitrary_workload(m_plan):
    tasks = cli.task_order(m_plan, "smoke")
    assert len(tasks) == 6
    assert {w["contract"]["rhs_count"] for w, _, _ in tasks} == {2, 8, 32}
    assert {rep for _, rep, _ in tasks} == {0}
    assert len({cli.base.canonical_sha256(w["case_specs"]) for w, _, _ in tasks}) == 1
    assert {arm for _, _, arm in tasks} == set(cli.M_ARMS)


def test_task2_and_task3_can_use_same_output_but_smoke_cannot_mix(monkeypatch, m_plan, tmp_path):
    plan = _bind_frozen(monkeypatch, m_plan)
    directory = tmp_path / "shared"
    first = cli.run_manifest(plan, directory, "formal")
    assert cli.run_manifest(plan, directory, "formal") == first
    assert first["arms"] == cli.M_ARMS
    with pytest.raises(ValueError, match="another"):
        cli.run_manifest(plan, directory, "smoke")


@pytest.mark.parametrize("mutation", ["missing_workload", "coverage", "budget", "portfolio", "source", "optimizer"])
def test_plan_rejects_population_or_protocol_drift(m_plan, mutation):
    plan = deepcopy(m_plan)
    if mutation == "missing_workload":
        plan["workloads"].pop()
    elif mutation == "coverage":
        plan["workloads"][0]["contract"]["coverage_threshold"] = 0.5
    elif mutation == "budget":
        plan["workloads"][0]["contract"]["proposal_budget"] = 4
    elif mutation == "portfolio":
        plan["portfolio_sha256"] = "f" * 64
    elif mutation == "source":
        plan["source_files"]["src/offline-fixture.py"] = "f" * 64
    else:
        plan["optimizer_versions"]["smac"] = "wrong-version"
    with pytest.raises(ValueError):
        cli.validate_plan(plan)


def test_development_bundle_cannot_overlap_any_evaluation_provenance(m_plan):
    plan = deepcopy(m_plan)
    bundle = plan["control_bundle"]
    bundle["source_provenance_sha256s"] = [cli.evaluation_sources(plan)[0]]
    plan["control_bundle"] = seal_artifact(bundle)
    with pytest.raises(ValueError, match="overlap"):
        cli.validate_plan(plan)


def test_freeze_binds_source_bundle_and_postfreeze_provider_settings(monkeypatch, m_plan):
    frozen = _bind_frozen(monkeypatch, m_plan)
    assert frozen["portfolio_sha256"] == portfolio_sha256()
    assert len(frozen["input_audits"]) == 105
    assert frozen["source_snapshot_sha256"] == m_plan["source_snapshot_sha256"]
    assert frozen["control_bundle"] == m_plan["control_bundle"]
    frozen["provider"]["model_id"] += "-changed"
    with pytest.raises(ValueError, match="frozen"):
        cli.validate_plan(frozen, frozen=True)


def test_preflight_rejects_late_rhs_hash_drift_before_any_worker(monkeypatch, m_plan):
    frozen = _bind_frozen(monkeypatch, m_plan)
    changed = deepcopy(frozen["input_audits"])
    target = next(w for w in frozen["workloads"] if w["contract"]["rhs_count"] == 32)
    changed[target["workload_id"]]["rhs_sha256s"][-1] = "changed-last-rhs"
    monkeypatch.setattr(cli, "check_inputs", lambda _: {"ready": True, "inputs": changed})
    with pytest.raises(ValueError, match="Inputs"):
        cli.preflight_execution(frozen)


def test_prepare_input_fingerprints_every_actual_rhs_and_actual_k():
    workload = m_workload(32)
    plan = {"study_kind": "m-presets", "horizon": 3}
    card, _, _, _, audit = cli.prepare_input(plan, workload, evidence=False)
    assert card.rhs_count == 32
    assert len(audit["rhs_sha256s"]) == len(set(audit["rhs_sha256s"])) == 32
    data = workload.model_dump(mode="json")
    data["rhs_seeds"][-1] = 999
    changed = cli.prepare_input(plan, FormalWorkload.model_validate(data), evidence=False)[-1]
    assert audit["matrix_sha256"] == changed["matrix_sha256"]
    assert audit["rhs_sha256s"][:-1] == changed["rhs_sha256s"][:-1]
    assert audit["rhs_sha256s"][-1] != changed["rhs_sha256s"][-1]
    assert audit["legal_preset_hashes"] == changed["legal_preset_hashes"]


def test_m_make_proposer_binds_original_bundle_without_live_calls(m_plan, tmp_path):
    card = cli.prepare_input({"study_kind": "m-presets", "horizon": 3}, m_workload(), evidence=False)[0]
    proposer = cli.make_proposer(m_plan, "model_based", card, [], tmp_path, seed=0)
    assert proposer.binding["control_bundle_artifact_sha256"] == m_plan["control_bundle"]["artifact_sha256"]
    assert proposer.propose(card).status == "parsed"


def test_all_unrun_results_remain_unknown_with_35_matrix_denominators(m_plan):
    manifest = dict(m_plan, run_kind="formal", protocol_sha256="a" * 64, input_audits={})
    report = analyze_matched(manifest, [], [], bootstrap_samples=10)
    assert report["expected_tasks"] == 210
    assert report["completed_tasks"] == report["recorded_tasks"] == 0
    assert set(report["by_rhs_count"]) == {"2", "8", "32"}
    for group in report["by_rhs_count"].values():
        assert group["matrix_count"] == group["assigned_runs_per_arm"] == 35
        for arm in group["arms"].values():
            assert arm["missing_runs"] == arm["unknown_runs"] == 35
            assert arm["rejected_runs"] == 0
            assert arm["acceptance_rate"] is None
            assert arm["acceptance_rate_bounds"] == [0.0, 1.0]


def test_validation_rejects_provider_outside_audited_transports(m_plan):
    plan = deepcopy(m_plan)
    plan["provider"]["provider"] = "scripted"
    with pytest.raises(ValueError, match="provider|transport|audited", check=lambda exc: True):
        cli.validate_plan(plan)


@pytest.mark.parametrize("field,value", [
    ("incumbent_min_relative_improvement", 0.05),
    ("incumbent_min_absolute_improvement_sec", 0.1),
    ("search_stopping_rule", "estimated_amortized_cost"),
    ("target_tolerance", 1e-6), ("peak_memory_bytes", 2**31),
    ("per_action_timeout_sec", 120.0), ("workload_deadline_sec", 900.0),
    ("allow_direct", False), ("deployment_repetitions", 2),
    ("workload_deadline_scope", "end_to_end_orchestration"),
])
def test_draft_cannot_reseal_changed_numerical_rules(m_plan, field, value):
    plan = deepcopy(m_plan)
    contract = plan["workloads"][0]["contract"]
    contract[field] = value
    contract["contract_id"] = "rebuttal-matched::" + cli.canonical_sha256({
        key: item for key, item in contract.items() if key != "contract_id"})
    with pytest.raises(ValueError, match="fixed numerical contract"):
        cli.validate_plan(plan)


@pytest.mark.parametrize("field,value", [
    ("knowledge_limit", 1), ("knowledge_path", "another-bank.json"),
    ("renderer", {"bins": 64, "resolution": 512}), ("epsilon_b", 1e-12),
    ("order_seed", 42), ("worker_timeout_sec", 1.0),
    ("source_plan_sha256", "f" * 64), ("baseline_git_commit", "unknown"),
])
def test_draft_cannot_change_other_declared_protocol_fields(m_plan, field, value):
    plan = deepcopy(m_plan)
    plan[field] = value
    with pytest.raises(ValueError):
        cli.validate_plan(plan)


@pytest.mark.parametrize("field,value", [
    ("rhs_seeds", [100, 101]), ("provenance_sha256s", ["f" * 64]),
])
def test_draft_cannot_replace_population_or_rhs_under_existing_ids(m_plan, field, value):
    plan = deepcopy(m_plan)
    plan["workloads"][0][field] = value
    with pytest.raises(ValueError, match="inputs, provenance"):
        cli.validate_plan(plan)


def test_draft_rejects_unpinned_optimizer_even_when_installed_version_agrees(monkeypatch, m_plan):
    plan = deepcopy(m_plan)
    plan["optimizer_versions"]["smac"] = "9.9.9"
    monkeypatch.setattr(cli, "optimizer_versions", lambda: plan["optimizer_versions"])
    with pytest.raises(ValueError, match="versions"):
        cli.validate_plan(plan)


def test_s_parameter_plan_fixes_six_slots_and_iterative_domain(monkeypatch):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"src/offline-fixture.py": "s" * 64})
    plan = cli.prepare_plan(SimpleNamespace(
        study="s-parameters", repetitions=1, provider_config=None, control_bundle=None))
    assert len(cli.task_order(plan, "formal")) == 70
    assert plan["selection_objective"] == "solve_time"
    for workload in plan["workloads"]:
        contract = workload["contract"]
        assert contract["proposal_budget"] == contract["trusted_execution_budget"] == 6
        assert contract["available_backends"] == ["hypre_native_session"]
        assert contract["allow_direct"] is False
        assert contract["incumbent_min_relative_improvement"] == 0
    plan["workloads"][0]["contract"]["allow_direct"] = True
    with pytest.raises(ValueError, match="fixed numerical contract"):
        cli.validate_plan(plan)

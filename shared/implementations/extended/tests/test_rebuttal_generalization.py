"""Offline Task 7 protocol/lineage checks; no paid API or solver execution."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_generalization as cli
from agentic_solver.formal_protocol import rebuttal_generalization as data
from agentic_solver.formal_protocol import rebuttal_generalization_retrieval as retrieval
from agentic_solver.formal_protocol.rebuttal_generalization_analysis import analyze
from agentic_solver.formal_protocol.rebuttal_smac import SharedParameterDomain
from test_rebuttal_feedback import _card


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"src/offline-fixture.py": "a" * 64})
    return cli.prepare_plan(SimpleNamespace(study="configuration", provider_config=None))


def test_population_is_ten_real_prespecified_matrices_not_parameter_variants():
    manifest = data.target_manifest()
    audit = data.source_isolation_audit()
    assert len(manifest["targets"]) == 10
    assert len(audit["source_groups"]) == 3
    assert len(audit["source_families"]) == 4
    assert audit["overlap_count"] == 0
    assert audit["original_main_count"] == 35
    assert audit["development_count"] == 7
    assert audit["e5_donor_count"] == 32
    assert len({w["provenance_sha256s"][0] for w in data.workloads()}) == 4
    assert [row["name"] for row in manifest["targets"]] == [
        "fd12", "fd15", "fd18", "sinc12", "sinc15", "sinc18", "cage9", "cage10",
        "dynamicSoaringProblem_8", "freeFlyingRobot_16",
    ]
    original = json.loads(data.OLD_MAIN.read_text())
    assert original["generator_counts"] == {"matrix_market": 29, "mfem_assembly": 6}
    assert data.file_sha256(data.TARGETS) == audit["source_hashes"][str(data.TARGETS.relative_to(data.ROOT))]


def test_configuration_and_retrieval_counts_and_no_model_repetition(plan):
    assert len(cli.task_order(plan, "formal")) == 30
    assert len(cli.task_order(plan, "smoke")) == 3
    assert plan["repetitions"] == [0]
    assert plan["horizon"] == 6
    other = cli.prepare_plan(SimpleNamespace(study="retrieval", provider_config=None))
    assert len(cli.task_order(other, "formal")) == 20
    assert len(cli.task_order(other, "smoke")) == 2
    assert [w["case_specs"] for w in plan["workloads"]] == [w["case_specs"] for w in other["workloads"]]
    assert plan["worker_timeout_sec"] + 1500 == other["worker_timeout_sec"]


def test_selected_six_panel_preserves_exact_original_entries():
    original = data.target_manifest()
    subset = data.target_manifest("subset6")
    assert [row["name"] for row in subset["targets"]] == [
        "fd12", "sinc15", "cage9", "cage10", "dynamicSoaringProblem_8", "freeFlyingRobot_16",
    ]
    assert all(row in original["targets"] for row in subset["targets"])
    assert len(original["targets"]) == 10
    audit = data.source_isolation_audit("subset6")
    assert len(audit["source_groups"]) == 3
    assert len(audit["source_families"]) == 4
    assert audit["overlap_count"] == 0
    assert str(data.SUBSET_TARGETS.relative_to(data.ROOT)) in audit["source_hashes"]


def test_subset_plan_has_eighteen_tasks_without_changing_retrieval_default(plan):
    subset = cli.prepare_plan(SimpleNamespace(study="configuration", provider_config=None, target_panel="subset6"))
    assert subset["target_panel"] == "subset6"
    assert len(subset["workloads"]) == 6
    assert len(cli.task_order(subset, "formal")) == 18
    assert subset["horizon"] == plan["horizon"] == 6
    assert subset["parameter_domain"] == plan["parameter_domain"]
    assert subset["replay"] == plan["replay"]
    assert subset["targets_sha256"] != plan["targets_sha256"]
    old_by_id = {row["workload_id"]: row for row in plan["workloads"]}
    assert all(row["contract"] == old_by_id[row["workload_id"]]["contract"] for row in subset["workloads"])
    retrieval_plan = cli.prepare_plan(SimpleNamespace(study="retrieval", provider_config=None))
    assert retrieval_plan["target_panel"] == "original10"
    assert len(cli.task_order(retrieval_plan, "formal")) == 20
    for original, replacement in ((plan, "subset6"), (subset, "original10")):
        changed = deepcopy(original)
        changed["target_panel"] = replacement
        with pytest.raises(ValueError, match="population"):
            cli.validate_plan(changed)


def test_subset_manifest_rejects_unselected_matrix(monkeypatch, tmp_path):
    subset = data.target_manifest("subset6")
    subset["targets"][0] = data.target_manifest()["targets"][1]
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(subset))
    monkeypatch.setattr(data, "SUBSET_TARGETS", path)
    with pytest.raises(ValueError, match="declared original-panel"):
        data.target_manifest("subset6")


def test_unknown_panel_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        data.target_manifest("arbitrary")


@pytest.mark.parametrize("study,action_timeout,deadline,improvement", [
    ("configuration", 120.0, 900.0, 0.0), ("retrieval", 300.0, 2400.0, 0.05),
])
def test_separate_contracts_preserve_task3b_or_historical_e5(study, action_timeout, deadline, improvement):
    workloads = data.workloads(study)
    for row in workloads:
        contract = row["contract"]
        assert contract["per_action_timeout_sec"] == action_timeout
        assert contract["workload_deadline_sec"] == deadline
        assert contract["incumbent_min_relative_improvement"] == improvement
        assert contract["proposal_budget"] == contract["trusted_execution_budget"] == 6
        assert contract["target_tolerance"] == 1e-8
        assert contract["peak_memory_bytes"] == 1073741824
        assert contract["search_stopping_rule"] == "fixed_horizon"


def test_configuration_contract_matches_shared_task3b_numerical_rules():
    original = cli.base.read_json(cli.base.BASE_PLAN)
    task3 = cli.matched._study_workloads(original, is_m=False)[0]["contract"]
    task7 = data.workloads("configuration")[0]["contract"]
    for field in ("target_tolerance", "coverage_threshold", "peak_memory_bytes", "allow_direct",
                  "available_backends", "admissible_solvers", "admissible_preconditioners",
                  "proposal_budget", "trusted_execution_budget", "per_action_timeout_sec",
                  "workload_deadline_sec", "incumbent_min_relative_improvement",
                  "incumbent_min_absolute_improvement_sec", "search_stopping_rule"):
        assert task7[field] == task3[field], field


@pytest.mark.parametrize("change", ["old_schema", "twenty_targets", "duplicate_hash"])
def test_old_or_duplicate_target_manifest_rejected(monkeypatch, tmp_path, change):
    manifest = data.target_manifest()
    if change == "old_schema":
        manifest["schema"] = "atsolver-task7-targets-v1"
    elif change == "twenty_targets":
        manifest["targets"] += deepcopy(manifest["targets"])
    else:
        manifest["targets"][1]["sha256"] = manifest["targets"][0]["sha256"]
    path = tmp_path / "targets.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(data, "TARGETS", path)
    with pytest.raises(ValueError):
        data.target_manifest()


def test_retrieval_rejects_configuration_budget_and_selection_rule(monkeypatch):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"test_fixture": "a" * 64})
    plan = cli.prepare_plan(SimpleNamespace(study="retrieval", provider_config=None))
    for field, value in data.STUDY_CONTRACTS["configuration"].items():
        changed = deepcopy(plan)
        changed["workloads"][0]["contract"][field] = value
        with pytest.raises(ValueError, match="population"):
            cli.validate_plan(changed)
    changed = deepcopy(plan)
    changed["worker_timeout_sec"] -= 1500
    with pytest.raises(ValueError, match="timeout"):
        cli.validate_plan(changed)


def test_old_twenty_target_protocol_and_changed_manifest_hash_fail_closed(plan):
    changed = deepcopy(plan)
    changed["schema_version"] = "atsolver-rebuttal-generalization-v1"
    with pytest.raises(ValueError, match="Unsupported"):
        cli.validate_plan(changed)
    changed = deepcopy(plan)
    changed["targets_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="lineage drift"):
        cli.validate_plan(changed)


@pytest.mark.parametrize("field,value", [("repetitions", [0, 1, 2]), ("repetitions", [False]),
    ("horizon", 3), ("knowledge_limit", 4), ("order_seed", 8), ("selection_objective", "deployment_time"),
    ("replay", {"warmups": 0, "measured_repetitions": 5}), ("parameter_domain", {}), ("arms", ["atsolver_parameters"])])
def test_protocol_drift_fails_closed(plan, field, value):
    changed = deepcopy(plan)
    changed[field] = value
    with pytest.raises(ValueError):
        cli.validate_plan(changed)


@pytest.mark.parametrize("field,value", [("proposal_budget", 7), ("peak_memory_bytes", 2000), ("relative_tolerance", 1e-6)])
def test_workload_contract_drift_fails(plan, field, value):
    plan["workloads"][0]["contract"][field] = value
    with pytest.raises(ValueError, match="population"):
        cli.validate_plan(plan)


def test_no_live_default_before_native_check_or_outputs(plan, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "preflight_execution", lambda _: pytest.fail("Must reject before preflight"))
    with pytest.raises(ValueError, match="allow-live-api"):
        cli.execute_searches(plan, tmp_path / "out", "formal")
    assert not (tmp_path / "out").exists()


def test_match_adapter_always_selects_s_domain(plan, monkeypatch):
    def prepare(p, workload, *, evidence):
        assert p["study_kind"] == "s-parameters"
        assert evidence is False
        return None, [], [], {}, {"parameter_domain": {}}
    monkeypatch.setattr(cli.matched, "prepare_input", prepare)
    cli.prepare_input(plan, cli.FormalWorkload.model_validate(plan["workloads"][0]), "smac_parameters")


def test_tried_list_contains_same_domain_but_no_outcome_details():
    card = _card()
    domain = SharedParameterDomain.from_card(card)
    messages = cli.TriedListParameterBuilder(domain)(card)
    payload = json.loads(messages[1].content)
    assert payload["mandatory_shared_parameter_domain"] == domain.spec()
    text = messages[1].content
    assert '"feedback"' not in text
    assert '"residual_history"' not in text


def test_real_archived_bank_retains_all_success_and_failure_rows():
    bank, catalog, spec = retrieval.load_bank()
    assert len(bank["cards"]) == len(catalog) == 32
    rows = [row for card in bank["cards"] for row in card["executions"]]
    assert len(rows) == 192
    assert sum(row["accepted"] for row in rows) == 145
    assert sum(not row["accepted"] for row in rows) == 47
    assert spec["top_k"] == 3
    assert bank["online_updates_allowed"] is False


def test_archived_bytes_cannot_change(monkeypatch):
    monkeypatch.setattr(retrieval, "file_sha256", lambda _: "0" * 64)
    with pytest.raises(ValueError, match="hash mismatch"):
        retrieval.load_bank()


def test_rank_reproduces_real_archived_e5_query_exactly():
    # Public input and selected scores recorded in the archived v3 E5 execution.
    query = {"n_rows": 65025, "nnz": 582169, "symmetry_error": 0.008908447427054416,
        "spd_confidence": "low", "eig_min_estimate": None, "eig_max_estimate": None,
        "diagonal_dominance_score": 1.0, "scaling_severity": 1.0373021091408157,
        "target_tolerance": 1e-8, "zero_diagonal_count": 0, "rhs_count": 1,
        "sequence_length": 1, "condition_estimate": None}
    bank, _, spec = retrieval.load_bank()
    ranked = sorted([(retrieval.rank_score(c["public_signature"], query, spec)[0], c["card_id"]) for c in bank["cards"]],
                    key=lambda row: (-row[0], row[1]))[:3]
    assert ranked == [(0.9757887218948377, "experience_0272b2c54fee3af72ca88ea3"),
                      (0.975696123159424, "experience_af08f339880492ac59c90b03"),
                      (0.950141503333272, "experience_4f6d055110f409702772a450")]


def test_family_filter_excludes_full_donor_families_and_audits_empty_result():
    cards, audit = retrieval.select_experience(_card(), target_families={"advdiff2d_supg", "helmholtz2d"})
    assert cards == [] and audit["empty_retrieval"] is True
    assert len(audit["excluded"]) == 32
    assert {r["reason"] for r in audit["excluded"]} == {"target_source_family_excluded"}


def test_public_experience_keeps_all_six_rows_and_strips_donor_ids():
    public, audit = retrieval.select_experience(_card(), target_families=set())
    assert len(public) == 3 and audit["shown_execution_rows"] == 18
    assert all(len(c["executions"]) == 6 for c in public)
    text = json.dumps(public)
    assert not any(value in text for value in audit["selected_card_ids"])
    assert "advdiff2d_supg" not in text and "helmholtz2d" not in text
    assert audit["online_updates"] is False


def test_retrieval_arm_changes_only_appended_experience(monkeypatch):
    card = _card()
    base_context = [{"knowledge": "fixed public guidance"}]
    base_audit = {"public_card_sha256": "same", "images": {"structure": "same-image"},
                  "knowledge_sha256": "same-knowledge"}
    monkeypatch.setattr(cli.matched, "prepare_input", lambda *args, **kwargs:
                        (card, ["same-image"], deepcopy(base_context), {"same": 1}, deepcopy(base_audit)))
    plan = {"study_kind": "retrieval", "isolation_audit": {"source_families": ["new/source"]}}
    knowledge = cli.prepare_input(plan, None, "knowledge")
    experience = cli.prepare_input(plan, None, "knowledge_experience")
    assert knowledge[:2] == experience[:2]
    assert knowledge[3] == experience[3]
    assert experience[2][:1] == knowledge[2]
    assert len(experience[2]) == 4
    assert sum(len(c["executions"]) for c in experience[2][1:]) == 18
    assert all(knowledge[-1][k] == experience[-1][k] for k in knowledge[-1])


def test_smoke_manifest_retains_full_frozen_hash_population(plan, tmp_path):
    manifest = cli.run_manifest(plan, tmp_path / "out", "smoke")
    assert len(manifest["workloads"]) == 10
    assert len(cli.task_order(manifest, "smoke")) == 3
    with pytest.raises(ValueError, match="another"):
        cli.run_manifest(plan, tmp_path / "out", "formal")


def test_empty_results_report_unknown_not_rejected(plan, tmp_path):
    manifest = dict(plan, run_kind="formal", protocol_sha256="fixture")
    report = analyze(manifest, tmp_path)
    assert report["expected_tasks"] == 30 and report["completed_tasks"] == 0
    assert all(g["unknown_runs"] == 10 and g["rejected_runs"] == 0 for g in report["groups"].values())
    assert len(report["family_groups"]) == 4
    assert report["replay_status"]["smac_parameters"] == {"search_unknown": 10}


def test_unassigned_result_directories_fail_closed(plan, tmp_path):
    (tmp_path / "tasks" / "foreign-task").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        analyze(dict(plan, run_kind="formal", protocol_sha256="fixture"), tmp_path)


def test_reference_recipe_gate_does_not_silently_drop_missing_capability():
    card = _card()
    capabilities = deepcopy(card.action_capabilities)
    capabilities["solver_preconditioner_pairs"] = [["fgmres", "none"]]
    with pytest.raises(ValueError, match="six reference"):
        cli.reference_proposals(card.model_copy(update={"action_capabilities": capabilities}))


def test_all_real_cached_input_preflights_when_assets_present():
    if not all(data.matrix_path(row).exists() for row in data.target_manifest()["targets"]):
        pytest.skip("Run the explicit download command for the real 10-matrix input audit")
    assert data.check_matrix_files()["ready"] is True

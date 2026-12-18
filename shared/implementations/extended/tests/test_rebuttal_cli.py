"""Offline preparation/preflight checks; no network or benchmark downloads."""
import argparse
from copy import deepcopy

import pytest

from agentic_solver.cli import run_rebuttal_six_slot as cli
from agentic_solver.benchmark.cases import list_smoke_suite, materialize_case
from agentic_solver.formal_protocol.schemas import FormalWorkload


def _plan(repetitions=1):
    return cli.prepare_plan(argparse.Namespace(
        base_plan=cli.BASE_PLAN, provider_config=None,
        action_timeout=120.0, numerical_budget=900.0, repetitions=repetitions,
    ))


def test_prepare_current_population_and_explicit_new_contract():
    plan = _plan()
    cli.validate_plan(plan)
    assert len(plan["workloads"]) == 35
    assert plan["provider"]["model_id"] == cli.read_json(cli.BASE_PLAN)["provider"]["model_id"]
    assert plan["provider"]["pricing_source"] is None
    for item in plan["workloads"]:
        c = item["contract"]
        assert c["proposal_budget"] == c["trusted_execution_budget"] == 6
        assert not c["allow_direct"] and "direct" not in c["admissible_solvers"]
        assert c["incumbent_min_relative_improvement"] == 0.05
        assert c["per_action_timeout_sec"] == 120
        assert c["workload_deadline_sec"] == 900
        assert c["target_tolerance"] == 1e-8
        assert c["peak_memory_bytes"] == 1024**3
    assert plan["repetitions"] == [0]
    assert len(cli.task_order(plan, "formal")) == 175
    assert len(cli.task_order(plan, "smoke")) == 5
    assert cli.task_order(plan, "formal") == cli.task_order(deepcopy(plan), "formal")
    assert cli.task_order(plan, "smoke")[0][0] == cli.task_order(plan, "formal")[0][0]


def test_numerical_replay_unchanged_with_one_model_search():
    plan = _plan()
    assert plan["replay"] == {"warmups": 1, "measured_repetitions": 5}


@pytest.mark.parametrize("repetitions", [0, 2, 3, 4, True, False, 1.0, "1", None])
def test_prepare_rejects_unsupported_repetition_count(repetitions):
    with pytest.raises(ValueError, match="repetitions"):
        _plan(repetitions)


@pytest.mark.parametrize("repetitions", [[], [1], [0, 1], [0, 1, 2], [0, 0, 0], [False], [0.0], None])
def test_validate_rejects_malformed_repetition_plan(repetitions):
    plan = _plan()
    plan["repetitions"] = repetitions
    with pytest.raises(ValueError, match="repetitions"):
        cli.validate_plan(plan)


@pytest.mark.parametrize("count,searches", [(1, 175)])
def test_cli_prepares_requested_count_without_execution(tmp_path, capsys, count, searches):
    path = tmp_path / "plan.json"
    assert cli.main(["prepare", "--repetitions", str(count), "--output", str(path)]) == 0
    plan = cli.read_json(path)
    cli.validate_plan(plan)
    assert plan["repetitions"] == list(range(count))
    assert f"{searches} searches" in capsys.readouterr().out


def test_cli_rejects_three_model_searches_before_creating_plan(tmp_path):
    path = tmp_path / "plan.json"
    with pytest.raises(SystemExit):
        cli.main(["prepare", "--repetitions", "3", "--output", str(path)])
    assert not path.exists()


def test_source_drift_rejected():
    plan = _plan()
    plan["source_snapshot_sha256"] = "changed"
    with pytest.raises(ValueError, match="Source"):
        cli.validate_plan(plan)


def test_unfrozen_or_bad_hash_rejected():
    plan = _plan()
    with pytest.raises(ValueError, match="frozen"):
        cli.validate_plan(plan, frozen=True)
    plan["state"] = "frozen"
    plan["protocol_sha256"] = cli.protocol_hash(plan)
    cli.validate_plan(plan, frozen=True)
    plan["order_seed"] += 1
    with pytest.raises(ValueError, match="frozen"):
        cli.validate_plan(plan, frozen=True)


def test_input_preparation_binds_exact_pixels_knowledge_matrix_rhs(monkeypatch):
    plan = _plan()
    case = materialize_case(list_smoke_suite()[0])
    monkeypatch.setattr(cli, "materialize_case", lambda _: case)
    w = FormalWorkload.model_validate(plan["workloads"][0])
    images, knowledge, stats, audit = cli.prepare_input(plan, w)
    assert len(images) == 4 and len(knowledge) == 3
    assert list(audit["images"]) == list(cli.PANELS)
    assert cli.prepare_input(plan, w)[-1] == audit
    assert stats and audit["matrix_sha256"] and audit["rhs_sha256"]


def test_manifest_rejects_smoke_formal_or_foreign_directory_mix(tmp_path):
    plan = _plan()
    plan["protocol_sha256"] = cli.protocol_hash(plan)
    out = tmp_path / "results"
    manifest = cli.run_manifest(plan, out, "smoke")
    assert len(manifest["workloads"]) == 1 and manifest["repetitions"] == [0]
    assert cli.run_manifest(plan, out, "smoke") == manifest
    with pytest.raises(ValueError, match="another protocol"):
        cli.run_manifest(plan, out, "formal")
    bad = tmp_path / "unrelated"
    bad.mkdir()
    (bad / "user-file").write_text("preserve me")
    with pytest.raises(ValueError, match="Nonempty"):
        cli.run_manifest(plan, bad, "formal")


def test_no_paid_call_without_explicit_flag(monkeypatch, tmp_path):
    plan = _plan()
    plan.update(state="frozen", native_binding={"test": True})
    plan["protocol_sha256"] = cli.protocol_hash(plan)
    monkeypatch.setattr(cli, "native_binding", lambda: {"test": True})
    monkeypatch.setattr(cli, "check_inputs", lambda _: pytest.fail("no input/provider work before flag"))
    with pytest.raises(ValueError, match="allow-live-api"):
        cli.execute_searches(plan, tmp_path / "output", "formal", False)


def test_native_guard_rejects_macos(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    with pytest.raises(ValueError, match="Linux"):
        cli.native_binding()


@pytest.mark.parametrize("field,value", [
    ("target_tolerance", 1e-6), ("coverage_threshold", 0.5),
    ("peak_memory_bytes", 2 * 1024**3), ("per_action_timeout_sec", 30.0),
    ("workload_deadline_sec", 60.0), ("workload_deadline_scope", "end_to_end_orchestration"),
    ("incumbent_min_relative_improvement", 0.0),
    ("incumbent_min_absolute_improvement_sec", 0.1),
    ("search_stopping_rule", "estimated_amortized_cost"),
])
def test_draft_contract_edits_cannot_change_approved_task01(field, value):
    plan = _plan()
    plan["workloads"][0]["contract"][field] = value
    with pytest.raises(ValueError, match="approved design"):
        cli.validate_plan(plan)


@pytest.mark.parametrize("field,value", [
    ("knowledge_limit", 2), ("knowledge_path", "different.json"),
    ("renderer", {"bins": 64, "resolution": 512}),
    ("epsilon_b", 1e-10), ("comparisons", ["atsolver_full-independent"]),
    ("fixed_proposal_horizon", 1), ("worker_timeout_sec", 1),
])
def test_draft_protocol_edits_fail_closed(field, value):
    plan = _plan()
    plan[field] = value
    with pytest.raises(ValueError):
        cli.validate_plan(plan)


def test_population_rhs_seed_and_domain_cannot_change_in_draft():
    for mutate in (
        lambda p: p["workloads"][0]["rhs_seeds"].__setitem__(0, 9182),
        lambda p: p["workloads"][0]["contract"]["admissible_solvers"].clear(),
        lambda p: p["workloads"][0].__setitem__("workload_id", "substituted"),
    ):
        plan = _plan()
        mutate(plan)
        with pytest.raises(ValueError):
            cli.validate_plan(plan)


def test_prepare_rejects_unapproved_numerical_limits():
    with pytest.raises(ValueError, match="120 s"):
        cli.prepare_plan(argparse.Namespace(
            base_plan=cli.BASE_PLAN, provider_config=None,
            action_timeout=30.0, numerical_budget=900.0, repetitions=1,
        ))


def test_source_snapshot_includes_python_preparation_and_native_headers():
    sources = cli.source_snapshot()
    assert "scripts/prepare_advisor_mfem_inputs.py" in sources
    assert "native/hypre_native_solver/sha256.hpp" in sources
    assert str(cli.BASE_PLAN.relative_to(cli.ROOT)) in sources

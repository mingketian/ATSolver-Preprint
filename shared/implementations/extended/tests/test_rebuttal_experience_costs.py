"""Actual archived-bank retrieval, synthetic query identity, no API or solver."""
import json
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_generalization as cli
from agentic_solver.cli.analyze_rebuttal_costs import main
from agentic_solver.formal_protocol import rebuttal_generalization_retrieval as retrieval
from agentic_solver.formal_protocol.rebuttal_experience_costs import measure_experience_costs
from test_rebuttal_feedback import _card
from test_rebuttal_generalization_analysis import retrieval_plan  # noqa: F401


@pytest.fixture
def bank_run(retrieval_plan, monkeypatch, tmp_path):
    query = _card()
    plan = retrieval_plan
    families = set(plan["isolation_audit"]["source_families"])
    _, audit = retrieval.select_experience(query, target_families=families)
    raw = cli.task_order(plan, plan["run_kind"])[0][0]
    wid = raw["workload_id"]
    expected = SimpleNamespace(result=SimpleNamespace(public_cards=[query]))
    monkeypatch.setattr(cli, "validate_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "validate_search_row", lambda *args: expected)
    (tmp_path / "manifest.json").write_text(json.dumps(plan))
    path = tmp_path / "tasks" / cli.base.task_id(wid, 0, "knowledge_experience") / "search.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"status": "completed", "input_audit": {"experience_retrieval": audit}}))
    return tmp_path, path


def test_real_frozen_bank_measured_without_claiming_historical_cost(bank_run):
    root, _ = bank_run
    report = measure_experience_costs(root, repeats=2)
    assert report["measured_queries"] == report["assigned_queries"] == 1
    assert report["storage"]["corpus_bytes"] == retrieval.BANK.stat().st_size
    assert report["storage"]["bundle_bytes"] > report["storage"]["corpus_bytes"]
    assert report["records"][0]["shown_execution_rows"] == 18
    assert report["records"][0]["retrieved_context_utf8_bytes"] > 0
    timing = report["records"][0]["retrieval_including_load_validation_sec"]
    assert timing["count"] == 2 and len(timing["samples_sec"]) == 2
    assert all(t >= 0 for t in timing["samples_sec"])
    assert report["accounting"]["historical_retrieval_time_sec"] is None
    assert report["accounting"]["complete_bank_build_wall_time_sec"] is None
    assert report["accounting"]["api_calls"] == report["accounting"]["numerical_executions"] == 0
    assert report["accounting"]["do_not_add_load_to_retrieval"] is True
    assert report["accounting"]["do_not_add_to_recorded_online_search"] is True
    json.dumps(report, allow_nan=False)


def test_microbenchmark_rejects_changed_frozen_retrieval(bank_run):
    root, path = bank_run
    row = json.loads(path.read_text())
    row["input_audit"]["experience_retrieval"]["selected_card_ids"] = []
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="frozen retrieval audit"):
        measure_experience_costs(root, repeats=1)


def test_microbenchmark_needs_completed_queries(bank_run):
    root, path = bank_run
    row = json.loads(path.read_text())
    row["status"] = "infrastructure_error"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="no completed"):
        measure_experience_costs(root, repeats=1)


@pytest.mark.parametrize("count", [True, 0, -1, 1001, 1.5])
def test_microbenchmark_validates_repeat_count(bank_run, count):
    with pytest.raises(ValueError, match="repeats"):
        measure_experience_costs(bank_run[0], repeats=count)


def test_microbenchmark_cli(bank_run, capsys):
    assert main(["experience", "--run-dir", str(bank_run[0]), "--repeats", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == "atsolver-experience-microbenchmark-v1"

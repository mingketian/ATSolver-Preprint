from __future__ import annotations

import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility.
    import tomli as tomllib

import agentic_solver
from agentic_solver.formal_protocol.metric_registry import formal_metric_registry
from agentic_solver.formal_protocol.schemas import ExecutionCharge, ProposalCharge


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_codebase_manifest_matches_installable_package_and_main_design() -> None:
    manifest = json.loads((REPO_ROOT / "CODEBASE_MANIFEST.json").read_text())
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())

    version = pyproject["project"]["version"]
    assert manifest["project"]["version"] == version == agentic_solver.__version__
    assert manifest["formal_scope"]["main_baselines"] == [
        "fixed_default",
        "direct_one_shot",
        "direct_best_of_n",
        "expert_guided_one_shot",
        "expert_guided_best_of_n",
    ]
    assert manifest["formal_scope"]["main_methods"] == [
        "atsolver",
        "best_of_n_seeded_atsolver",
    ]
    assert manifest["formal_scope"]["primary_research_questions"] == [
        "C1",
        "C2",
        "C3",
        "C4",
        "RQ3-M retained",
    ]
    dataset = json.loads(
        (REPO_ROOT / manifest["benchmark_candidate"]["dataset"]).read_text()
    )
    benchmark = manifest["benchmark_candidate"]
    assert benchmark["base_problem_count"] == 35
    assert benchmark["case_count"] == 35
    assert benchmark["development_case_count"] == 7
    assert benchmark["family_group_count"] == 32
    assert benchmark["generator_counts"] == {
        "matrix_market": 29,
        "mfem_assembly": 6,
    }
    assert benchmark["regime_descriptor_counts"] == {"S": 35, "M": 12, "Q": 4}
    assert dataset["base_problem_count"] == 35
    assert dataset["case_count"] == 35
    assert dataset["family_group_count"] == 32
    registry = formal_metric_registry()
    assert registry["metric_count"] == 63
    metric_ids = {row["metric_id"] for row in registry["metrics"]}
    assert {
        "proposal_count",
        "trusted_execution_count",
        "setup_time",
        "solve_time",
        "verify_time",
        "process_peak_rss",
        "provider_calls",
        "provider_tokens",
        "provider_latency",
        "provider_cost",
        "provider_failures",
        "typed_failure_composition",
        "multimodal_input_accounting",
        "wasted_proposal_slots_before_first_acceptance",
        "resource_conditioned_selected_configuration",
    } <= metric_ids
    assert {
        "provider_latency_sec",
        "input_tokens",
        "output_tokens",
        "provider_cost_usd",
        "provider_status",
    } <= set(ProposalCharge.model_fields)
    assert {
        "setup_time_sec",
        "solve_time_sec",
        "verify_time_sec",
        "peak_rss_bytes",
        "failure_stage",
        "failure_category",
    } <= set(ExecutionCharge.model_fields)
    assert manifest["metric_registry"] == {
        "canonical_estimand_count": registry["metric_count"],
        "paper320_and_legacy_names_are_aliases": True,
        "registry_schema": registry["schema_version"],
    }

    for relative_path in manifest["authoritative_paths"].values():
        assert (REPO_ROOT / relative_path).exists(), relative_path

from __future__ import annotations

import ast
import base64
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import agentic_solver.cli.run_final_research_study as study_runner

from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
    paper_execution_jobs,
    study_status,
)
from agentic_solver.formal_protocol.feedback_study_assets import (
    build_rq2_feedback_source_plan,
)
from agentic_solver.formal_protocol.campaign_plan import (
    load_campaign_plan,
    verify_campaign_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    build_feedback_study_population_candidate,
    build_rag_study_population_candidate,
    formal_population_violations,
)
from agentic_solver.formal_protocol.rag_study_assets import (
    build_rag_corpus_template_plan,
)
from agentic_solver.cli.run_final_research_study import (
    _load_verified_study_job_completion,
    _job_analysis_arguments,
    _preflight,
    _preflight_frozen_study_jobs,
    _report_primary,
    _run_ready_jobs,
    _write_completion_marker,
)
from scripts.build_final_results_pdf import build_primary_study_pdf


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "study/four_contributions_v3/STUDY_SPEC.json"
PRIMARY_POPULATION = (
    ROOT
    / "configs/formal_protocol/final_native_study/"
    "confirmatory_outcome_blind_454_140_34/population_manifest.candidate.json"
)
SECONDARY_POPULATION = (
    ROOT
    / "configs/formal_protocol/final_native_study/"
    "unified_benchmark_450_140_30.population.candidate.json"
)
CORPUS_DONOR = (
    ROOT
    / "configs/formal_protocol/final_native_study/rag/"
    "native_rag_corpus_campaign.candidate.json"
)
NATIVE_DONOR = (
    ROOT
    / "configs/formal_protocol/final_native_study/"
    "confirmatory_outcome_blind_454_140_34/core_systems/atsolver.candidate.json"
)


def _dependent_assets_module():
    path = ROOT / "scripts/prepare_final_dependent_study_assets.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_final_dependent_study_assets", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rq2_assets_module():
    path = ROOT / "scripts/prepare_final_rq2_feedback_assets.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_final_rq2_feedback_assets", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rq3_assets_module():
    path = ROOT / "scripts/prepare_final_rq3_m_control_assets.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_final_rq3_m_control_assets", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _c4_assets_module():
    path = ROOT / "scripts/prepare_c4_experience_assets.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_c4_experience_assets", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _c3_reprobe_module():
    path = ROOT / "scripts/reprobe_c3_resource_routes.py"
    spec = importlib.util.spec_from_file_location(
        "reprobe_c3_resource_routes", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contribution_builder_module():
    path = ROOT / "scripts/build_contribution_plans.py"
    spec = importlib.util.spec_from_file_location("build_contribution_plans", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fill_level", [0, 1, 2, 4])
def test_c3_fill_builder_emits_a_complete_native_ilu_contract(fill_level: int) -> None:
    from agentic_linear_solver.hypre_native_backend import normalize_configuration

    action = _contribution_builder_module()._scripted_iluk_action(fill_level)
    configuration = action.action.configuration

    assert configuration == normalize_configuration(
        configuration,
        trusted_spd=False,
    )
    assert configuration["preconditioner"]["ilu"] == {
        "type": "bj-iluk",
        "fill_level": fill_level,
        "max_nnz_row": 200,
        "drop_threshold": 1.0e-2,
        "reordering": 1,
        "tri_solve": 1,
        "lower_jacobi_iters": 5,
        "upper_jacobi_iters": 5,
        "schur_max_iter": 3,
        "nsh_drop_threshold": 1.0e-2,
    }


def _research_preparation_module():
    path = ROOT / "scripts/prepare_final_research_study.py"
    spec = importlib.util.spec_from_file_location("prepare_final_research_study", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _freeze_study_module():
    path = ROOT / "tools/freeze_final_research_study.py"
    tools_root = str(ROOT / "tools")
    if tools_root not in sys.path:
        sys.path.insert(0, tools_root)
    spec = importlib.util.spec_from_file_location(
        "freeze_final_research_study", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_study_blueprint_covers_required_research_components() -> None:
    spec = load_final_study_spec(SPEC)
    ids = {job.job_id for job in spec.jobs}

    assert spec.spec_role == "generation_blueprint"
    # The active paper lineage uses only the advisor-screened population.
    # Legacy 628-case and compatibility plans remain available but unpooled.
    assert spec.primary_regime_counts == {"S": 35, "M": 105, "Q": 70}
    assert spec.secondary_regime_counts == {}
    assert spec.primary_research_questions == ["C1", "C2", "C3", "C4", "C5"]
    assert spec.primary_contrasts == [
        "C1/RQ1:structured_free_parent_vs_independent_best_of_n",
        "C1/RQ2:structured_feedback_vs_scalar_feedback_with_placebo",
        "C2:channel_G_vs_channel_C",
        "C3:contract_conditioned_setup_class_adaptation",
        "C4:knowledge_vs_no_rag_and_static_text",
        "C5-M:atsolver_vs_frozen_expert_break_even",
        "C5-Q:joint_structured_vs_carryover_prespecified_rebuild",
    ]
    assert spec.secondary_extensions == [
        "prespecified_sensitivity_axes",
        "legacy_628_and_compatibility_code_preserved_but_not_pooled",
    ]
    assert {
        job.job_id for job in spec.jobs if job.required_for_primary_claim
    } == {
        "mechanism_rq1_matched_feedback",
        "mechanism_rq2_fixed_parent",
            "mechanism_rq3_m_amortization",
            "mechanism_rq3_q_lifecycle",
            "mechanism_rq3_q_policy_transition",
        "c2_multimodal_channels",
        "c3_memory_cap_sweep",
        "c4_retrieval_channels",
    }
    # Section 3.9's hierarchical bootstrap resamples repetitions within
    # workloads, so a single repetition makes that procedure impossible.
    assert spec.provider_repetition_labels == [0, 1, 2]
    assert spec.bootstrap_samples == 10000
    assert len([job for job in spec.jobs if job.stage == "core"]) == 7
    # The 2026-09 contribution jobs declare no candidate plan yet; each says
    # why it is blocked, which the job validator already enforces.
    assert all(
        (ROOT / job.candidate_plan).is_file()
        for job in spec.jobs
        if job.candidate_plan is not None
    )
    assert {
        "mechanism_rq1_matched_feedback",
        "sensitivity_rq1_budget_2",
        "sensitivity_rq1_budget_6",
        "rq2_feedback_bank_source",
        "mechanism_rq2_fixed_parent",
        "mechanism_rq3_m_amortization",
        "mechanism_rq3_q_lifecycle",
        "mechanism_rq3_q_policy_transition",
        "c3_fill_sweep",
        "c3_memory_cap_sweep",
        "c3_tolerance_sweep",
        "c2_multimodal_channels",
        "c4_experience_corpus",
        "c4_retrieval_channels",
        "sensitivity_repair_slack_2",
        "sensitivity_repair_slack_6",
        "sensitivity_best_of_n_width_6",
        "sensitivity_best_of_n_width_12",
        "sensitivity_frontier_width_3",
    } <= ids
    c4 = spec.job("c4_retrieval_channels")
    assert c4.dependencies == ["c4_experience_corpus"]
    assert c4.blocked_reason is not None
    q_extension = spec.job("mechanism_rq3_q_lifecycle")
    assert q_extension.evidence_tier == "confirmatory_c5_all_changed_sequence_lifecycle"
    assert q_extension.required_for_primary_claim is True
    q_policy_extension = spec.job("mechanism_rq3_q_policy_transition")
    assert q_policy_extension.evidence_tier == "confirmatory_c5_mixed_transition_lifecycle"
    assert q_policy_extension.required_for_primary_claim is True
    rq2 = spec.job("mechanism_rq2_fixed_parent")
    assert rq2.dependencies == ["rq2_feedback_bank_source"]
    assert rq2.blocked_reason is not None


def test_complete_study_has_one_strict_paper_execution_order() -> None:
    spec = load_final_study_spec(SPEC)
    ordered = paper_execution_jobs(spec)
    ids = [job.job_id for job in ordered]

    assert ids == [
        "core_fixed_default",
        "core_direct_one_shot",
        "core_direct_best_of_n",
        "core_expert_guided_one_shot",
        "core_expert_guided_best_of_n",
        "core_atsolver",
        "core_best_of_n_seeded_atsolver",
        "mechanism_rq1_matched_feedback",
        "rq2_feedback_bank_source",
        "mechanism_rq2_fixed_parent",
        "c2_multimodal_channels",
        "c3_memory_cap_sweep",
        "c3_tolerance_sweep",
        "c3_fill_sweep",
        "c4_experience_corpus",
        "c4_retrieval_channels",
        "rq3_m_control_calibration",
        "mechanism_rq3_m_amortization",
        "mechanism_rq3_q_lifecycle",
        "mechanism_rq3_q_policy_transition",
        "sensitivity_rq1_budget_2",
        "sensitivity_rq1_budget_6",
        "sensitivity_repair_slack_2",
        "sensitivity_repair_slack_6",
        "sensitivity_best_of_n_width_6",
        "sensitivity_best_of_n_width_12",
        "sensitivity_frontier_width_3",
        "ablation_independent_best_of_total_calls",
    ]
    assert ids.index("mechanism_rq1_matched_feedback") < ids.index(
        "rq2_feedback_bank_source"
    ) < ids.index("mechanism_rq2_fixed_parent")
    assert ids.index("mechanism_rq2_fixed_parent") < ids.index(
        "c2_multimodal_channels"
    ) < ids.index("c3_memory_cap_sweep") < ids.index("c4_experience_corpus")
    assert ids.index("c4_retrieval_channels") < ids.index(
        "rq3_m_control_calibration"
    ) < ids.index("mechanism_rq3_m_amortization")
    assert ids.index("mechanism_rq3_m_amortization") < ids.index(
        "mechanism_rq3_q_lifecycle"
    ) < ids.index("sensitivity_rq1_budget_2")


def test_feedback_bank_uses_development_calibration_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    spec = load_final_study_spec(SPEC)
    command: list[str] = []

    def fake_run(argv: list[str], *, repo_root: Path):
        del repo_root
        command.extend(argv)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(
        "agentic_solver.cli.run_final_research_study._run",
        fake_run,
    )
    status = _preflight(
        repo_root=ROOT,
        job=spec.job("rq2_feedback_bank_source"),
        plan=tmp_path / "plan.json",
        population=tmp_path / "population.json",
        output=tmp_path / "preflight.json",
        allow_missing_live_key=True,
    )

    assert status == 0
    assert command[command.index("--mode") + 1] == "calibration"


def test_job_level_analysis_uses_frozen_campaign_seed() -> None:
    plan = load_campaign_plan(NATIVE_DONOR, require_frozen=False)
    spec = load_final_study_spec(SPEC)

    arguments = _job_analysis_arguments(plan)

    assert arguments == [
        "--bootstrap-samples",
        str(plan.bootstrap_samples),
        "--seed",
        str(plan.analysis_seed),
    ]
    assert plan.analysis_seed != spec.bootstrap_seed


def test_study_status_never_promotes_draft_candidates_to_formal() -> None:
    spec = load_final_study_spec(SPEC)
    payload = study_status(spec=spec, repo_root=ROOT)

    assert payload["job_count"] == len(spec.jobs)
    assert payload["runnable_job_count"] == 0
    assert all(not row["runnable_formal"] for row in payload["jobs"])


def test_study_preflights_every_currently_frozen_job_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = load_final_study_spec(SPEC)
    jobs = []
    for index, job in enumerate(source.jobs):
        jobs.append(
            job.model_copy(
                update=(
                    {"frozen_plan": "unit-plan.json", "blocked_reason": None}
                    if index == 0
                    else {"frozen_plan": None, "blocked_reason": "unit checkpoint"}
                )
            )
        )
    spec = source.model_copy(
        update={"spec_role": "generated_execution_spec", "jobs": jobs}
    )
    plan = tmp_path / "unit-plan.json"
    population = tmp_path / "unit-population.json"
    plan.write_text("{}\n", encoding="utf-8")
    population.write_text("{}\n", encoding="utf-8")
    calls = []

    monkeypatch.setattr(
        "agentic_solver.cli.run_final_research_study.resolve_job_paths",
        lambda **_kwargs: (plan, population),
    )
    monkeypatch.setattr(
        "agentic_solver.cli.run_final_research_study._validate_repetition_labels",
        lambda *_args, **_kwargs: None,
    )

    def fake_preflight(**kwargs):
        calls.append(kwargs["job"].job_id)
        kwargs["output"].write_text('{"status":"pass"}\n', encoding="utf-8")
        return 0

    monkeypatch.setattr(
        "agentic_solver.cli.run_final_research_study._preflight", fake_preflight
    )
    index = _preflight_frozen_study_jobs(
        repo_root=ROOT,
        spec=spec,
        output_root=tmp_path / "results",
        include_compatibility=True,
    )

    payload = json.loads(index.read_text(encoding="utf-8"))
    assert calls == [source.jobs[0].job_id]
    assert payload["provider_calls_made"] == 0
    assert payload["checked_jobs"][0]["job_id"] == source.jobs[0].job_id


def test_c3_formal_host_reprobe_is_complete_and_provider_free(
    tmp_path: Path,
) -> None:
    module = _c3_reprobe_module()
    output = tmp_path / "c3-reprobe.json"
    module._prepare(
        source_path=(
            ROOT
            / "study/four_contributions_v3/plans/"
            "c3_memory_cap_sweep.candidate.json"
        ),
        output_path=output,
    )
    plan = load_campaign_plan(output, require_frozen=False)

    assert plan.status == "draft"
    assert plan.purpose == "development_pilot"
    assert plan.seeds == [0]
    assert plan.rq1_arms == ["fixed_expert"]
    assert len(plan.workloads) == 105
    assert not __import__(
        "agentic_solver.formal_protocol.arm_selection",
        fromlist=["plan_requires_live_provider"],
    ).plan_requires_live_provider(plan)


def test_c3_reprobe_counts_only_real_provider_attempts() -> None:
    module = _c3_reprobe_module()
    attempts = [
        SimpleNamespace(provider_trace=None),
        SimpleNamespace(provider_trace={}),
        SimpleNamespace(provider_trace={"status_code": 200}),
    ]

    assert module._external_provider_attempt_count(attempts) == 1


def test_c3_reprobe_reads_the_preregistered_historical_route_map() -> None:
    module = _c3_reprobe_module()
    plan = load_campaign_plan(
        ROOT
        / "study/four_contributions_v3/plans/"
        "c3_memory_cap_sweep.candidate.json",
        require_frozen=False,
    )

    probe = module._historical_route_probe(dict(plan.evaluation_panel))

    assert probe["Castrillon/denormal"]["routes"]["192"] == "iterative_only"
    assert probe["GHS_indef/helm3d01"]["routes"]["4096"] == "direct_only"


def test_c3_reprobe_historical_route_map_is_a_calibration_subset() -> None:
    module = _c3_reprobe_module()
    plan = load_campaign_plan(
        ROOT
        / "study/four_contributions_v3/plans/"
        "c3_memory_cap_sweep.candidate.json",
        require_frozen=False,
    )

    probe = module._historical_route_probe(dict(plan.evaluation_panel))

    assert len(probe) == 7
    assert len(plan.workloads) == 105


def test_c3_reprobe_accepts_an_informative_complete_current_host_map() -> None:
    module = _c3_reprobe_module()
    rows = []
    for index in range(35):
        for cap in (192, 512, 4096):
            observed = "iterative_only"
            if index == 0 and cap == 4096:
                observed = "both"
            rows.append(
                {
                    "case_id": f"case-{index}",
                    "family": f"family-{index // 2}",
                    "memory_cap_mib": cap,
                    "observed_route_class": observed,
                }
            )

    route_map, metrics = module._formal_host_route_grid(rows)

    assert len(route_map) == 35
    assert route_map["case-0"]["family"] == "family-0"
    assert route_map["case-1"]["family"] == "family-0"
    assert metrics["cap_grid_informative"] is True
    assert metrics["direct_separation_matrix_count"] == 1


def test_c3_formal_host_map_binding_rejects_unsealed_or_incomplete_audits(
    tmp_path: Path,
) -> None:
    module = _contribution_builder_module()
    path = tmp_path / "audit.json"
    payload = {
        "schema_version": "atsolver-c3-formal-host-reprobe-v1",
        "status": "formal_host_route_map_ready",
        "campaign_count": 105,
        "provider_attempt_count": 0,
        "cap_grid_informative": True,
        "campaign_set_sha256": "a" * 64,
        "historical_route_drift_count": 0,
        "formal_host_route_map": {
            f"family-{index}": {
                "routes": {
                    "192": "iterative_only",
                    "512": "iterative_only",
                    "4096": "both",
                }
            }
            for index in range(35)
        },
    }
    payload["artifact_sha256"] = canonical_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = module._load_c3_formal_host_probe(path)
    assert loaded["artifact_sha256"] == payload["artifact_sha256"]

    payload["formal_host_route_map"].pop("family-34")
    payload["artifact_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "artifact_sha256"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="complete 35 x 3"):
        module._load_c3_formal_host_probe(path)


def test_secure_study_runner_enters_the_native_cgroup_wrapper() -> None:
    launcher = (
        ROOT / "scripts/run_final_research_study_secure_prompt.sh"
    ).read_text(encoding="utf-8")
    scope = (ROOT / "scripts/with_native_cgroup.sh").read_text(encoding="utf-8")
    build = (ROOT / "scripts/build_native_resource_launcher.sh").read_text(
        encoding="utf-8"
    )

    assert "scripts/with_native_cgroup.sh" in launcher
    assert "systemd-run --user --scope" in scope
    assert "ATSOLVER_NATIVE_CGROUP_PARENT" in scope
    assert ".native-deps/install/autopcg/bin" in build


def test_slurm_step_wrapper_separates_controller_from_frozen_worker_cap() -> None:
    wrapper = (ROOT / "scripts/with_native_slurm_step.sh").read_text(
        encoding="utf-8"
    )

    assert "ATSOLVER_NATIVE_CGROUP_SCOPE_MODE=slurm_step_external" in wrapper
    assert "ATSOLVER_SLURM_STEP_RECEIPT_ROOT" in wrapper
    assert "ATSOLVER_SLURM_STEP_SRUN" in wrapper
    assert "job_${SLURM_JOB_ID}" in wrapper


def test_study_completion_marker_binds_plan_population_and_artifact_sentinels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = tmp_path / "plan.frozen.json"
    population_path = tmp_path / "population.json"
    plan_path.write_text("{}\n", encoding="utf-8")
    population_path.write_text('{"population":"unit"}\n', encoding="utf-8")
    job_root = tmp_path / "results" / "unit_job"
    campaigns = job_root / "campaigns"
    campaigns.mkdir(parents=True)
    campaign_index = campaigns / "formal_campaign_index.json"
    campaign_index.write_text('{"status":"complete"}\n', encoding="utf-8")

    plan = SimpleNamespace(plan_sha256="a" * 64, protocol_sha256="b" * 64)
    monkeypatch.setattr(
        "agentic_solver.cli.run_final_research_study.load_campaign_plan",
        lambda *_args, **_kwargs: plan,
    )
    spec = SimpleNamespace(
        study_id="unit-study",
        provider_repetition_labels=[0, 1, 2],
    )
    job = SimpleNamespace(
        job_id="unit_job",
        evidence_tier="unit",
        frozen_plan=str(plan_path),
        population_manifest=str(population_path),
    )

    _write_completion_marker(
        result_root=job_root,
        spec=spec,
        job=job,
        plan=plan_path,
        population=population_path,
        artifacts={"campaigns": str(campaigns)},
    )
    marker = _load_verified_study_job_completion(
        result_root=tmp_path / "results",
        job=job,
        spec=spec,
        repo_root=tmp_path,
    )
    assert marker["schema_version"] == "atsolver-study-job-completion-v2"
    assert marker["plan_sha256"] == "a" * 64

    marker_path = job_root / "STUDY_JOB_COMPLETE.json"
    wrong_study = json.loads(marker_path.read_text(encoding="utf-8"))
    wrong_study["study_id"] = "different-study"
    wrong_study["completion_sha256"] = None
    wrong_study["completion_sha256"] = canonical_sha256(wrong_study)
    marker_path.write_text(
        json.dumps(wrong_study, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="study mismatch"):
        _load_verified_study_job_completion(
            result_root=tmp_path / "results",
            job=job,
            spec=spec,
            repo_root=tmp_path,
        )
    _write_completion_marker(
        result_root=job_root,
        spec=spec,
        job=job,
        plan=plan_path,
        population=population_path,
        artifacts={"campaigns": str(campaigns)},
    )

    campaign_index.write_text('{"status":"tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        _load_verified_study_job_completion(
            result_root=tmp_path / "results",
            job=job,
            spec=spec,
            repo_root=tmp_path,
        )


def test_primary_report_does_not_wait_for_secondary_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_final_study_spec(SPEC)
    result_root = tmp_path / "results"
    artifact_specs = {
        "mechanism_rq1_matched_feedback": (
            "primary_rq1_matched_feedback_table.tex",
            ["success_at_k.csv"],
            "rq1_success_at_k",
        ),
        "mechanism_rq2_fixed_parent": (
            "primary_rq2_fixed_parent_feedback_table.tex",
            ["f2_parent_child_ledger.csv"],
            "f2_feedback_recovery",
        ),
        "mechanism_rq3_m_amortization": (
            "primary_rq3m_setup_amortization_table.tex",
            ["rq3m_primary_amortization.csv", "rq3m_setup_class_by_k.csv"],
            "rq3m_setup_class_and_break_even",
        ),
        "mechanism_rq3_q_lifecycle": (
            "primary_c5q_sequence_lifecycle_table.tex",
            ["rq3q_sequence_steps.csv"],
            "c5_q_sequence_cumulative_cost",
        ),
        "mechanism_rq3_q_policy_transition": (
            "primary_c5q_sequence_lifecycle_table.tex",
            ["rq3q_sequence_steps.csv"],
            "c5_q_sequence_cumulative_cost",
        ),
        "c2_multimodal_channels": (
            "primary_c2_multimodal_channel_table.tex",
            ["c2_channel_ledger.csv"],
            "c2_multimodal_channel_outcomes",
        ),
        "c3_memory_cap_sweep": (
            "primary_c3_memory_adaptation_table.tex",
            [
                "c3_resource_condition_ledger.csv",
                "c3_cap_conditioned_adaptation_ledger.csv",
            ],
            "c3_ram_conditioned_adaptation",
        ),
        "c4_retrieval_channels": (
            "primary_c4_retrieval_table.tex",
            ["c4_retrieval_channel_ledger.csv"],
            "c4_retrieval_wasted_trials",
        ),
    }
    for job in spec.jobs:
        if not job.required_for_primary_claim:
            continue
        job_root = result_root / job.job_id
        public = job_root / "evidence/public"
        public.mkdir(parents=True)
        (job_root / "STUDY_JOB_COMPLETE.json").write_text("{}\n", encoding="utf-8")
        (public / "evidence_bundle_summary.json").write_text("{}\n", encoding="utf-8")
        (public / "extended_effect_sizes.csv").write_text("metric\n", encoding="utf-8")
        (public / "claim_evidence_matrix.json").write_text("{}\n", encoding="utf-8")
        table, ledgers, figure = artifact_specs[job.job_id]
        (public / table).write_text(
            f"% {job.job_id}\n", encoding="utf-8"
        )
        for ledger in ledgers:
            (public / ledger).write_text("metric\n", encoding="utf-8")
        figure_dir = job_root / "evidence/figures"
        figure_dir.mkdir(parents=True)
        for suffix in (".pdf", ".svg", ".png"):
            content = (
                base64.b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
                    "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                )
                if suffix == ".png"
                else b"figure"
            )
            (figure_dir / f"{figure}{suffix}").write_bytes(content)

    verified_jobs = []

    def verified(*, result_root, job, spec, repo_root):
        verified_jobs.append(job.job_id)
        return (result_root / job.job_id / "STUDY_JOB_COMPLETE.json").is_file()

    monkeypatch.setattr(study_runner, "_verified_job_is_complete", verified)
    index = _report_primary(
        repo_root=ROOT,
        spec=spec,
        result_root=result_root,
        output_dir=tmp_path / "primary_report",
    )

    payload = json.loads(index.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "atsolver-primary-report-index-v2"
    assert {row["job_id"] for row in payload["jobs"]} == set(artifact_specs)
    assert len(payload["artifact_sha256s"]) == 68
    assert set(verified_jobs) == {
        job.job_id for job in spec.jobs if job.required_for_primary_claim
    }
    assert (tmp_path / "primary_report/PRIMARY_TABLES.tex").is_file()
    assert (tmp_path / "primary_report/README.md").is_file()
    pdf = tmp_path / "primary_report/ATSOLVER_RESULTS.pdf"
    build_primary_study_pdf(
        primary_root=tmp_path / "primary_report",
        output=pdf,
        commit="deadbee",
        run_label="test-run",
    )
    assert pdf.read_bytes().startswith(b"%PDF")
    assert not (result_root / "rag_rq4_off_vs_compatible").exists()


def test_primary_report_rejects_an_unverified_completion_marker(tmp_path: Path) -> None:
    spec = load_final_study_spec(SPEC)
    job = next(job for job in spec.jobs if job.required_for_primary_claim)
    marker = tmp_path / "results" / job.job_id / "STUDY_JOB_COMPLETE.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="invalid study completion marker"):
        _report_primary(
            repo_root=ROOT,
            spec=spec,
            result_root=tmp_path / "results",
            output_dir=tmp_path / "primary_report",
        )


def test_sensitivity_report_uses_the_current_budget_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_final_study_spec(SPEC)
    commands = []
    monkeypatch.setattr(
        study_runner,
        "_run",
        lambda command, **_kwargs: commands.append(command),
    )

    outputs = study_runner._report_sensitivity(
        repo_root=ROOT,
        spec=spec,
        result_root=tmp_path / "results",
        output_dir=tmp_path / "report",
    )

    rendered = "\n".join(" ".join(command) for command in commands)
    assert "sensitivity_best_of_n_width_6" in rendered
    assert "sensitivity_frontier_width_3" in rendered
    assert "sensitivity_best_of_n_width_4" not in rendered
    assert "sensitivity_frontier_width_4" not in rendered
    budget = json.loads(
        (Path(outputs["matched_proposal_budget"]) / "SENSITIVITY_INDEX.json").read_text(
            encoding="utf-8"
        )
    )
    assert [row["job_id"] for row in budget["conditions"]] == [
        "sensitivity_rq1_budget_2",
        "mechanism_rq1_matched_feedback",
        "sensitivity_rq1_budget_6",
    ]


def test_study_spec_rejects_dependency_cycles() -> None:
    spec = load_final_study_spec(SPEC)
    jobs = list(spec.jobs)
    first = jobs[0].model_copy(update={"dependencies": [jobs[1].job_id]})
    second = jobs[1].model_copy(update={"dependencies": [jobs[0].job_id]})

    with pytest.raises(ValueError, match="cycle"):
        FinalStudySpec.model_validate(
            {
                **spec.model_dump(mode="json"),
                "jobs": [first, second, *jobs[2:]],
            }
        )


def test_c4_asset_successor_unblocks_draft_without_freezing() -> None:
    module = _c4_assets_module()
    source = load_final_study_spec(SPEC)
    successor = module.c4_successor_study_spec(
        source=source,
        c4_candidate=ROOT / "generated/c4.candidate.json",
        repo_root=ROOT,
        output_label="unit",
    )

    job = successor.job("c4_retrieval_channels")
    assert job.blocked_reason is None
    assert job.frozen_plan is None
    assert job.dependencies == ["c4_experience_corpus"]
    assert job.candidate_plan is not None
    assert job.candidate_plan.startswith("generated/")
    assert successor.study_id == source.study_id
    assert successor.job("mechanism_rq2_fixed_parent") == source.job(
        "mechanism_rq2_fixed_parent"
    )


def test_rq2_feedback_successor_is_independent_of_rag() -> None:
    module = _rq2_assets_module()
    source = load_final_study_spec(SPEC)
    successor = module.rq2_successor_study_spec(
        source=source,
        rq2_candidate=ROOT / "generated/rq2.candidate.json",
        repo_root=ROOT,
        output_label="unit",
    )

    rq2 = successor.job("mechanism_rq2_fixed_parent")
    assert rq2.blocked_reason is None
    assert rq2.dependencies == ["rq2_feedback_bank_source"]
    assert "rag_corpus" not in rq2.dependencies
    assert successor.study_id == source.study_id
    assert successor.job("c4_retrieval_channels") == source.job(
        "c4_retrieval_channels"
    )


def test_rq3_m_control_successor_is_independent_of_other_assets() -> None:
    module = _rq3_assets_module()
    source = load_final_study_spec(SPEC)
    successor = module.rq3_m_successor_study_spec(
        source=source,
        rq3_candidate=ROOT / "generated/rq3m.candidate.json",
        repo_root=ROOT,
        output_label="unit",
    )

    rq3 = successor.job("mechanism_rq3_m_amortization")
    assert rq3.blocked_reason is None
    assert rq3.frozen_plan is None
    assert rq3.dependencies == ["rq3_m_control_calibration"]
    assert rq3.candidate_plan == "generated/rq3m.candidate.json"
    assert successor.study_id == source.study_id
    assert successor.job("c4_retrieval_channels") == source.job(
        "c4_retrieval_channels"
    )


def test_freeze_copies_only_semantically_required_bound_inputs(tmp_path: Path) -> None:
    module = _freeze_study_module()
    plan_dir = tmp_path / "candidate"
    review_dir = tmp_path / "review"
    frozen_dir = tmp_path / "frozen"
    plan_dir.mkdir()
    review_dir.mkdir()
    frozen_dir.mkdir()
    corpus = plan_dir / "corpus.json"
    corpus.write_text('{"corpus_sha256":"unit"}\n', encoding="utf-8")
    plan = SimpleNamespace(
        workloads=[SimpleNamespace(research_questions=["RQ1"])],
        evaluation_panel={"comparison_protocol": "c4_retrieval_channels_v1"},
        retrieval_corpus_path="corpus.json",
        # These stale fields are inherited by old templates but are irrelevant
        # unless the current plan declares the matching protocol.
        f2_placebo_bank_path="missing-placebo.json",
        rq3_m_control_bundle_path="missing-rq3.json",
    )

    declared = module._copy_bound_plan_inputs(
        plan=plan,
        plan_path=plan_dir / "plan.json",
        destination=review_dir,
    )
    promoted = module._promote_bound_plan_inputs(
        source=review_dir,
        destination=frozen_dir,
        declared=declared,
    )

    assert set(declared) == {"retrieval_corpus_path"}
    assert promoted["retrieval_corpus_path"].read_bytes() == corpus.read_bytes()


def test_freeze_accepts_only_passed_self_hashed_release_audits(
    tmp_path: Path,
) -> None:
    module = _freeze_study_module()
    path = tmp_path / "audit.json"
    payload = {
        "schema_version": "unit-audit-v1",
        "status": "formal_host_route_map_ready",
    }
    payload["artifact_sha256"] = canonical_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")

    binding = module._validated_release_audit(path)
    assert binding["status"] == "formal_host_route_map_ready"
    assert binding["self_hash"] == payload["artifact_sha256"]

    payload["status"] = "cap_redesign_and_refreeze_required_before_gemini"
    payload["artifact_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if key != "artifact_sha256"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass"):
        module._validated_release_audit(path)


def test_rag_population_is_prespecified_and_evaluation_disjoint() -> None:
    base = json.loads(PRIMARY_POPULATION.read_text(encoding="utf-8"))
    population = build_rag_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )

    assert population["split_counts"] == {
        "development": 6,
        "experience_corpus": 51,
        "formal_evaluation": 760,
    }
    assert not formal_population_violations(
        population,
        allowed_statuses={"ready_for_review"},
    )
    corpus = [
        row for row in population["rows"] if row["split"] == "experience_corpus"
    ]
    evaluation = [
        row for row in population["rows"] if row["split"] == "formal_evaluation"
    ]
    assert len({row["matrix_sha256"] for row in corpus}) == 51
    assert not (
        {row["matrix_sha256"] for row in corpus}
        & {row["matrix_sha256"] for row in evaluation}
    )
    assert not (
        {row["family_group"] for row in corpus}
        & {row["family_group"] for row in evaluation}
    )


def test_auxiliary_populations_support_the_disclosed_620_benchmark() -> None:
    base = json.loads(SECONDARY_POPULATION.read_text(encoding="utf-8"))
    rag = build_rag_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    feedback = build_feedback_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )

    assert rag["split_counts"] == {
        "development": 6,
        "experience_corpus": 51,
        "formal_evaluation": 732,
    }
    assert feedback["split_counts"] == {
        "development": 6,
        "development_feedback_source": 51,
        "formal_evaluation": 732,
    }
    assert rag["rag_experience_corpus_design"]["formal_evaluation_row_count"] == 732
    assert feedback["rq2_feedback_source_design"]["formal_evaluation_row_count"] == 732


def test_rag_and_rq2_sources_use_distinct_matrices_and_provenance() -> None:
    base = json.loads(PRIMARY_POPULATION.read_text(encoding="utf-8"))
    rag = build_rag_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    rq2 = build_feedback_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    rag_rows = [row for row in rag["rows"] if row["split"] == "experience_corpus"]
    rq2_rows = [
        row
        for row in rq2["rows"]
        if row["split"] == "development_feedback_source"
    ]

    assert len(rag_rows) == len(rq2_rows) == 51
    assert not (
        {row["benchmark_spec_sha256"] for row in rag_rows}
        & {row["benchmark_spec_sha256"] for row in rq2_rows}
    )
    assert not (
        {row["matrix_sha256"] for row in rag_rows}
        & {row["matrix_sha256"] for row in rq2_rows}
    )


def test_rag_corpus_plan_is_built_only_from_corpus_split() -> None:
    base = json.loads(PRIMARY_POPULATION.read_text(encoding="utf-8"))
    population = build_rag_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    donor = load_campaign_plan(CORPUS_DONOR, require_frozen=False)
    plan = build_rag_corpus_template_plan(
        population=population,
        donor_plan=donor,
        protocol_sha256="a" * 64,
        provider_repetition_labels=[0, 1, 2],
    )
    corpus_provenance = {
        row["benchmark_spec_sha256"]
        for row in population["rows"]
        if row["split"] == "experience_corpus"
    }
    plan_provenance = {
        provenance
        for item in plan.workloads
        for provenance in item.workload.provenance_sha256s
    }

    assert verify_campaign_plan(plan)
    assert plan.seeds == [0, 1, 2]
    assert len(plan.workloads) == 51
    assert plan_provenance == corpus_provenance
    assert all(item.fixed_action is None for item in plan.workloads)
    assert plan.evaluation_panel["implementation_sha256"] == "a" * 64


def test_rq2_feedback_source_is_standalone_and_not_retrieval_evidence() -> None:
    base = json.loads(PRIMARY_POPULATION.read_text(encoding="utf-8"))
    population = build_feedback_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    donor = load_campaign_plan(NATIVE_DONOR, require_frozen=False)
    plan = build_rq2_feedback_source_plan(
        population=population,
        donor_plan=donor,
        protocol_sha256="a" * 64,
        provider_repetition_labels=[0, 1, 2],
    )

    assert verify_campaign_plan(plan)
    assert plan.purpose == "development_pilot"
    assert plan.retrieval_corpus_path is None
    assert plan.evaluation_panel["artifact_role"] == "rq2_development_feedback_source"
    assert plan.evaluation_panel["retrieval_card_promotion_allowed"] is False
    assert plan.evaluation_panel["efficacy_evidence_allowed"] is False
    assert plan.evaluation_panel["evidence_tier"] == "development"
    assert plan.evaluation_panel["source_split"] == "development_feedback_source"
    assert len(plan.workloads) == 51
    assert population["schema_version"] == (
        "atsolver-unified-smq-rq2-feedback-population-v1"
    )
    assert "rag_experience_corpus_design" not in population
    assert population["rq2_feedback_source_design"]["source_id"] == (
        "rq2_feedback_source"
    )
    assert population["rq2_feedback_source_design"]["source_split"] == (
        "development_feedback_source"
    )
    assert population["rq2_feedback_source_design"]["promotion_rule"] == (
        "real_failed_trusted_outcomes_only"
    )
    assert population["split_counts"]["development_feedback_source"] == 51
    assert "experience_corpus" not in population["split_counts"]


def test_study_preparation_validates_rq2_source_independently_of_rag(
    tmp_path: Path,
) -> None:
    module = _research_preparation_module()
    base = json.loads(PRIMARY_POPULATION.read_text(encoding="utf-8"))
    rag_population = build_rag_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    feedback_population = build_feedback_study_population_candidate(
        base_population=base,
        repo_root=ROOT,
    )
    rag_plan = build_rag_corpus_template_plan(
        population=rag_population,
        donor_plan=load_campaign_plan(CORPUS_DONOR, require_frozen=False),
        protocol_sha256="a" * 64,
        provider_repetition_labels=[0, 1, 2],
    )
    feedback_plan = build_rq2_feedback_source_plan(
        population=feedback_population,
        donor_plan=load_campaign_plan(NATIVE_DONOR, require_frozen=False),
        protocol_sha256="a" * 64,
        provider_repetition_labels=[0, 1, 2],
    )
    rag_population_path = tmp_path / "rag_population.json"
    feedback_population_path = tmp_path / "feedback_population.json"
    rag_plan_path = tmp_path / "rag_plan.json"
    feedback_plan_path = tmp_path / "feedback_plan.json"
    rag_population_path.write_text(json.dumps(rag_population), encoding="utf-8")
    feedback_population_path.write_text(
        json.dumps(feedback_population), encoding="utf-8"
    )
    rag_plan_path.write_text(rag_plan.model_dump_json(), encoding="utf-8")
    feedback_plan_path.write_text(feedback_plan.model_dump_json(), encoding="utf-8")

    module._validate_study_population(
        rag_population=rag_population_path,
        feedback_population=feedback_population_path,
        rag_corpus_plan=rag_plan_path,
        rq2_feedback_source_plan=feedback_plan_path,
    )


def test_run_ready_never_executes_draft_or_blocked_jobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = load_final_study_spec(SPEC)

    _run_ready_jobs(
        repo_root=ROOT,
        spec=spec,
        output_root=tmp_path,
        resume=False,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["executed"] == []
    assert payload["skipped_complete"] == []
    assert set(payload["blocked"]) == {job.job_id for job in spec.jobs}
    assert all(not path.is_file() for path in tmp_path.rglob("STUDY_JOB_COMPLETE.json"))


def test_candidate_preparation_covers_every_compatibility_tier() -> None:
    source = (ROOT / "scripts/prepare_final_research_study.py").read_text(
        encoding="utf-8"
    )

    assert "_build_compatibility_candidates(" in source
    assert "compatibility_external_stress_64" in source
    assert "compatibility_mathematical_screening_12" in source
    assert "compatibility_paper320" in source
    assert "compatibility_legacy167" in source
    assert "provider_repetition_labels" in source


def test_campaign_cli_routes_rq3_controls_only_to_rq3_m() -> None:
    source = (ROOT / "src/agentic_solver/cli/run_formal_campaign.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    calls = {
        node.func.id: {keyword.arg for keyword in node.keywords}
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"run_rq1_matched_campaign", "run_rq3_m_campaign"}
    }
    assert "rq3_control_proposers" not in calls["run_rq1_matched_campaign"]
    assert "rq3_control_proposers" in calls["run_rq3_m_campaign"]


def test_campaign_cli_routes_fixed_actions_to_rq1_scripted_sweeps() -> None:
    source = (
        ROOT / "src/agentic_solver/cli/run_formal_campaign.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    rq1_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_rq1_matched_campaign"
    ]
    assert len(rq1_calls) == 1
    keywords = {keyword.arg for keyword in rq1_calls[0].keywords}
    assert "fixed_action_response" in keywords

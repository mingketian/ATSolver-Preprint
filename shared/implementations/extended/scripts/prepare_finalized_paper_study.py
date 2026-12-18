#!/usr/bin/env python3
"""Regenerate the one finalized paper study on the advisor's matrix population."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from agentic_solver.cli.snapshot_formal_implementation import (
    build_implementation_snapshot,
)
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import FinalStudyJob, FinalStudySpec
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json


STUDY_RELATIVE = Path("study/four_contributions_v3")
RESEARCH_POPULATION = STUDY_RELATIVE / "population/research_v1.population.candidate.json"
DEVELOPMENT_POPULATION = STUDY_RELATIVE / "population/development_v1.population.candidate.json"
RESEARCH_BASE = STUDY_RELATIVE / "population/research_v1.base.candidate.json"
DEVELOPMENT_BASE = STUDY_RELATIVE / "population/development_v1.base.candidate.json"
PLAN_ROOT = STUDY_RELATIVE / "plans"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--study-root", type=Path)
    parser.add_argument("--c3-route-audit", type=Path)
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    study = (
        args.study_root.resolve()
        if args.study_root is not None
        else root / STUDY_RELATIVE
    )
    if study != (root / STUDY_RELATIVE).resolve():
        raise SystemExit(
            "the finalized study has one canonical location: "
            f"{(root / STUDY_RELATIVE).resolve()}"
        )

    snapshot = build_implementation_snapshot(
        repo_root=root, label="finalized-paper-study-authoring"
    )
    implementation_sha256 = snapshot["snapshot_sha256"]
    research_population = root / RESEARCH_POPULATION
    development_population = root / DEVELOPMENT_POPULATION
    research_population_payload = json.loads(
        research_population.read_text(encoding="utf-8")
    )
    research_base = root / RESEARCH_BASE
    development_base = root / DEVELOPMENT_BASE
    plans = root / PLAN_ROOT
    hypre_receipt = root / (
        ".hypre-native-deps/install/autopcg/bin/"
        "autopcg-hypre-native-solver.receipt.json"
    )
    superlu_receipt = root / (
        ".native-deps/install/autopcg/bin/"
        "autopcg-superlu-serial-session.receipt.json"
    )
    if hypre_receipt.is_file() != superlu_receipt.is_file():
        raise SystemExit(
            "native receipt set is incomplete; build both HYPRE and serial SuperLU "
            "or remove both receipts before candidate plan generation"
        )
    current_native_receipts = hypre_receipt.is_file()
    native_receipt_args = (
        "--hypre-build-receipt",
        str(hypre_receipt),
        "--superlu-build-receipt",
        str(superlu_receipt),
    ) if current_native_receipts else ()

    _run(
        root,
        "scripts/build_advisor_base_plan.py",
        "--population",
        str(research_population),
        "--checksums",
        str(study / "population/matrix_checksums.candidate.json"),
        "--template-plan",
        str(
            root
            / "configs/formal_protocol/final_native_study/core_systems/atsolver.candidate.json"
        ),
        "--output",
        str(research_base),
        "--plan-id",
        "advisor-research-v1-base",
        "--purpose",
        "formal_evaluation",
        *native_receipt_args,
    )
    _run(
        root,
        "scripts/build_advisor_base_plan.py",
        "--population",
        str(development_population),
        "--template-plan",
        str(research_base),
        "--output",
        str(development_base),
        "--plan-id",
        "advisor-development-v1-base",
        "--purpose",
        "experience_corpus_build",
        *native_receipt_args,
    )

    for path in (research_base, development_base):
        plan = load_campaign_plan(path, require_frozen=False)
        if plan.protocol_sha256 != implementation_sha256:
            raise SystemExit(f"base plan snapshot drift: {path}")

    _run(
        root,
        "scripts/build_final_core_comparison_plans.py",
        "--template-plan",
        str(research_base),
        "--output-dir",
        str(plans / "core"),
        "--sensitivity-output-dir",
        str(plans / "sensitivity"),
        "--implementation-sha256",
        implementation_sha256,
        "--protocol-sha256",
        implementation_sha256,
        "--benchmark-evidence-tier",
        "teacher_screened_primary_population",
        *(
            native_receipt_args
            if current_native_receipts
            else ("--native-binding-source-plan", str(research_base))
        ),
        "--best-of-n-width",
        "3",
        "--frontier-width",
        "2",
        "--repairs-per-branch",
        "2",
        "--seeds",
        "0",
        "1",
        "2",
    )
    _run(
        root,
        "scripts/build_advisor_rq_plans.py",
        "--base-plan",
        str(research_base),
        "--development-base-plan",
        str(development_base),
        "--rq1-source",
        str(
            root
            / "configs/formal_protocol/final_native_study/mechanisms/rq1_matched_feedback.candidate.json"
        ),
        "--rq2-source",
        str(
            root
            / "configs/formal_protocol/final_native_study/mechanisms/rq2_fixed_parent_template.candidate.json"
        ),
        "--rq3m-source",
        str(
            root
            / "configs/formal_protocol/final_native_study/mechanisms/rq3_m_native_amortization.candidate.json"
        ),
        "--rq3q-lifecycle-source",
        str(
            root
            / "configs/formal_protocol/final_native_study/mechanisms/rq3_q_native_lifecycle.candidate.json"
        ),
        "--rq3q-policy-source",
        str(
            root
            / "configs/formal_protocol/final_native_study/mechanisms/rq3_q_policy_transition.candidate.json"
        ),
        "--output-dir",
        str(plans),
        "--implementation-sha256",
        implementation_sha256,
        "--budget-grid",
        "2,3,6",
        "--rhs-counts",
        "2,8,32",
    )
    contribution_args = [
        "scripts/build_contribution_plans.py",
        "--base-plan",
        str(research_base),
        "--output-dir",
        str(plans),
        "--implementation-sha256",
        implementation_sha256,
    ]
    if args.c3_route_audit is not None:
        contribution_args.extend(
            ["--c3-route-audit", str(args.c3_route_audit.resolve())]
        )
    _run(
        root,
        *contribution_args,
    )

    spec = _study_spec()
    atomic_write_json(study / "STUDY_SPEC.json", spec.model_dump(mode="json"))
    atomic_write_json(study / "implementation_snapshot.candidate.json", snapshot)

    declared_plans = {
        job.job_id: root / str(job.candidate_plan)
        for job in spec.jobs
        if job.candidate_plan is not None
    }
    missing = sorted(
        job_id for job_id, path in declared_plans.items() if not path.is_file()
    )
    protocol_hashes = {
        load_campaign_plan(path, require_frozen=False).protocol_sha256
        for path in declared_plans.values()
    }
    if missing or protocol_hashes != {implementation_sha256}:
        raise SystemExit(
            f"final study generation failed: missing={missing}, "
            f"protocol_hashes={sorted(protocol_hashes)}"
        )
    c3_plan = load_campaign_plan(
        declared_plans["c3_memory_cap_sweep"], require_frozen=False
    )
    c3_panel = dict(c3_plan.evaluation_panel)
    c3_route_map_bound = bool(c3_panel.get("probe"))
    preparation = {
        "schema_version": "atsolver-finalized-paper-preparation-v1",
        "status": (
            "candidate_plans_generated_blocked_pending_c3_formal_host_reprobe"
            if not c3_route_map_bound
            else
            "candidate_plans_generated_require_input_preparation_review_freeze_"
            "and_dependent_assets"
            if research_population_payload.get("freeze_blockers")
            else "candidate_plans_generated_require_review_freeze_and_dependent_assets"
        ),
        "implementation_sha256": implementation_sha256,
        "study_spec": str(STUDY_RELATIVE / "STUDY_SPEC.json"),
        "study_spec_sha256": canonical_sha256(spec.model_dump(mode="json")),
        "research_population": str(RESEARCH_POPULATION),
        "development_population": str(DEVELOPMENT_POPULATION),
        "research_workloads": 35,
        "development_workloads": 7,
        "research_input_freeze_blockers": list(
            research_population_payload.get("freeze_blockers") or []
        ),
        "native_binding_mode": (
            "current_linux_build_receipts" if current_native_receipts
            else "reviewed_template_binding_no_local_receipts"
        ),
        "c3_formal_host_route_map_bound": c3_route_map_bound,
        "c3_formal_host_reprobe_artifact_sha256": c3_panel.get(
            "formal_host_reprobe_artifact_sha256"
        ),
        "c3_formal_host_reprobe_campaign_set_sha256": c3_panel.get(
            "formal_host_reprobe_campaign_set_sha256"
        ),
        "provider_repetition_labels": [0, 1, 2],
        "job_count": len(spec.jobs),
        "plan_sha256s": {
            job_id: load_campaign_plan(path, require_frozen=False).plan_sha256
            for job_id, path in sorted(declared_plans.items())
        },
        "dependent_checkpoints": {
            "mechanism_rq2_fixed_parent": "rq2_feedback_bank_source",
            "mechanism_rq3_m_amortization": "rq3_m_control_calibration",
            "c4_retrieval_channels": "c4_experience_corpus",
        },
        "legacy_experiments": (
            "preserved_under_configs_and_superseded_versions_but_not_pooled_or_"
            "executed_by_this_advisor_population_manifest"
        ),
    }
    preparation["preparation_sha256"] = canonical_sha256(preparation)
    atomic_write_json(study / "PREPARATION_INDEX.json", preparation)
    print(json.dumps(preparation, indent=2, sort_keys=True))
    return 0


def _job(
    job_id: str,
    stage: str,
    evidence_tier: str,
    candidate_plan: Path,
    *,
    population: Path = RESEARCH_POPULATION,
    runner: str = "formal",
    dependencies: list[str] | None = None,
    blocked_reason: str | None = None,
    required: bool = False,
    notes: str,
) -> FinalStudyJob:
    return FinalStudyJob(
        job_id=job_id,
        stage=stage,
        evidence_tier=evidence_tier,
        candidate_plan=str(candidate_plan),
        frozen_plan=None,
        population_manifest=str(population),
        runner=runner,
        dependencies=list(dependencies or []),
        blocked_reason=blocked_reason,
        required_for_primary_claim=required,
        notes=notes,
    )


def _study_spec() -> FinalStudySpec:
    jobs: list[FinalStudyJob] = []
    for system in (
        "fixed_default",
        "direct_one_shot",
        "direct_best_of_n",
        "expert_guided_one_shot",
        "expert_guided_best_of_n",
        "atsolver",
        "best_of_n_seeded_atsolver",
    ):
        jobs.append(
            _job(
                f"core_{system}",
                "core",
                "descriptive_advisor_research_v1_35",
                PLAN_ROOT / f"core/{system}.candidate.json",
                runner="core",
                notes=(
                    "Seven-system reference on the complete advisor 35-matrix "
                    "population; never pooled with mechanism contrasts."
                ),
            )
        )
    jobs.extend(
        [
            _job(
                "mechanism_rq1_matched_feedback",
                "mechanism",
                "confirmatory_c1_matched_feedback",
                PLAN_ROOT / "mechanism_rq1_matched_feedback.candidate.json",
                required=True,
                notes=(
                    "C1 five-rung matched B=3 ladder on all 35 advisor matrices; "
                    "structured sequential feedback versus independent Best-of-3."
                ),
            ),
            _job(
                "rq2_feedback_bank_source",
                "feedback_bank",
                "evaluation_disjoint_advisor_development_feedback",
                PLAN_ROOT / "rq2_feedback_bank_source.candidate.json",
                population=DEVELOPMENT_POPULATION,
                runner="feedback_bank",
                notes=(
                    "Seven advisor development cases produce real failed records for "
                    "the C1/RQ2 placebo bank; never efficacy evidence."
                ),
            ),
            _job(
                "mechanism_rq2_fixed_parent",
                "mechanism",
                "confirmatory_c1_fixed_parent_after_placebo_binding",
                PLAN_ROOT / "mechanism_rq2_fixed_parent.candidate.json",
                dependencies=["rq2_feedback_bank_source"],
                blocked_reason="requires_real_disjoint_placebo_bank_binding",
                required=True,
                notes=(
                    "C1 attribution: one frozen weak parent per advisor matrix and "
                    "none/scalar/structured/placebo child projections."
                ),
            ),
            _job(
                "rq3_m_control_calibration",
                "control_calibration",
                "evaluation_disjoint_advisor_development_control_calibration",
                PLAN_ROOT / "rq3_m_control_calibration.candidate.json",
                population=DEVELOPMENT_POPULATION,
                runner="control_calibration",
                notes=(
                    "Provider-free five-action portfolio calibration on the seven "
                    "advisor development cases crossed with K=2,4,8,16,32."
                ),
            ),
            _job(
                "mechanism_rq3_m_amortization",
                "mechanism",
                "confirmatory_c5_multi_rhs_after_control_binding",
                PLAN_ROOT / "mechanism_rq3_m_amortization.candidate.json",
                dependencies=["rq3_m_control_calibration"],
                blocked_reason="requires_frozen_disjoint_rq3m_control_bundle_binding",
                required=True,
                notes=(
                    "C5-M lifecycle-aware configuration on all 35 advisor "
                    "operators crossed with complete RHS batches K=2,8,32."
                ),
            ),
            _job(
                "mechanism_rq3_q_lifecycle",
                "mechanism",
                "confirmatory_c5_all_changed_sequence_lifecycle",
                PLAN_ROOT / "mechanism_rq3_q_lifecycle.candidate.json",
                required=True,
                notes=(
                    "C5-Q all-changed diagonal-perturbation sequences derived from "
                    "all 35 checksum-verified advisor matrices."
                ),
            ),
            _job(
                "mechanism_rq3_q_policy_transition",
                "mechanism",
                "confirmatory_c5_mixed_transition_lifecycle",
                PLAN_ROOT / "mechanism_rq3_q_policy_transition.candidate.json",
                required=True,
                notes=(
                    "C5-Q mixed identical/changed transition sequences derived from "
                    "all 35 checksum-verified advisor matrices."
                ),
            ),
            _job(
                "c3_fill_sweep",
                "resource_sweep",
                "prespecified_c3_model_free_fill_diagnostic",
                PLAN_ROOT / "c3_fill_sweep.candidate.json",
                notes="C3 scripted ILU(k) 0/1/2/4 by tolerance; no provider calls.",
            ),
            _job(
                "c3_memory_cap_sweep",
                "resource_sweep",
                "confirmatory_c3_resource_adaptation",
                PLAN_ROOT / "c3_memory_cap_sweep.candidate.json",
                required=True,
                notes=(
                    "C3 fixed expert, one-shot and full ATSolver at kernel-enforced "
                    "192/512/4096 MiB; execution-host re-probe is mandatory before freeze."
                ),
            ),
            _job(
                "c3_tolerance_sweep",
                "resource_sweep",
                "supporting_c3_tolerance_adaptation",
                PLAN_ROOT / "c3_tolerance_sweep.candidate.json",
                notes="C3 tolerance axis at 1e-6/1e-8/1e-10 with memory held fixed.",
            ),
            _job(
                "c2_multimodal_channels",
                "multimodal",
                "confirmatory_c2_multimodal_channel",
                PLAN_ROOT / "c2_multimodal_channels.candidate.json",
                required=True,
                notes=(
                    "C2-v2 C/D/E/G over all 35 advisor research workloads at one "
                    "shot (420 run units): byte-identical numeric card and render "
                    "statistics, with pixels as the sole intervention."
                ),
            ),
            _job(
                "c4_experience_corpus",
                "rag_corpus",
                "evaluation_disjoint_advisor_development_experience",
                DEVELOPMENT_BASE,
                population=DEVELOPMENT_POPULATION,
                runner="rag_corpus",
                notes=(
                    "Seven advisor development cases produce verifier-backed, "
                    "family-blocked C4 experience cards; never efficacy evidence."
                ),
            ),
            _job(
                "c4_retrieval_channels",
                "retrieval",
                "confirmatory_c4_knowledge_and_experience",
                PLAN_ROOT / "c4_retrieval_channels.candidate.json",
                dependencies=["c4_experience_corpus"],
                blocked_reason="requires_frozen_family_disjoint_experience_corpus_binding",
                required=True,
                notes=(
                    "C4 no-RAG/knowledge/knowledge+experience/static-text; knowledge "
                    "and static control are exactly 4096 canonical UTF-8 bytes."
                ),
            ),
        ]
    )
    for budget in (2, 6):
        jobs.append(
            _job(
                f"sensitivity_rq1_budget_{budget}",
                "sensitivity",
                "prespecified_c1_budget_sensitivity",
                PLAN_ROOT / f"sensitivity_rq1_budget_{budget}.candidate.json",
                notes=(
                    f"C1 matched-budget sensitivity at B={budget}; never pooled "
                    "with the B=3 confirmatory contrast."
                ),
            )
        )
    for axis, value in (
        ("repair_slack", 2),
        ("repair_slack", 6),
        ("best_of_n_width", 6),
        ("best_of_n_width", 12),
        ("frontier_width", 3),
    ):
        jobs.append(
            _job(
                f"sensitivity_{axis}_{value}",
                "sensitivity",
                "prespecified_ofat_diagnostic",
                PLAN_ROOT / f"sensitivity/{axis}_{value}.candidate.json",
                notes="One-factor-at-a-time diagnostic; never selects a setting post hoc.",
            )
        )
    jobs.append(
        _job(
            "ablation_independent_best_of_total_calls",
            "matched_call_ablation",
            "supporting_matched_total_call_ablation",
            PLAN_ROOT / "core/independent_best_of_total_calls_ablation.candidate.json",
            runner="core",
            notes="Independent search matched to ATSolver's total provider-call count.",
        )
    )
    return FinalStudySpec(
        schema_version="atsolver-five-contribution-study-v4",
        study_id="atsolver-iclr2027-final-advisor-matrix-study-v2",
        spec_role="generation_blueprint",
        primary_population=str(RESEARCH_POPULATION),
        primary_regime_counts={"S": 35, "M": 105, "Q": 70},
        secondary_regime_counts={},
        primary_research_questions=["C1", "C2", "C3", "C4", "C5"],
        primary_contrasts=[
            "C1/RQ1:structured_free_parent_vs_independent_best_of_n",
            "C1/RQ2:structured_feedback_vs_scalar_feedback_with_placebo",
            "C2:channel_G_vs_channel_C",
            "C3:contract_conditioned_setup_class_adaptation",
            "C4:knowledge_vs_no_rag_and_static_text",
            "C5-M:atsolver_vs_frozen_expert_break_even",
            "C5-Q:joint_structured_vs_carryover_prespecified_rebuild",
        ],
        secondary_extensions=[
            "prespecified_sensitivity_axes",
            "legacy_628_and_compatibility_code_preserved_but_not_pooled",
        ],
        provider_repetition_labels=[0, 1, 2],
        bootstrap_samples=10000,
        bootstrap_seed=20260820,
        jobs=jobs,
    )


def _run(root: Path, script: str, *arguments: str) -> None:
    environment = dict(os.environ)
    source = str(root / "src")
    environment["PYTHONPATH"] = (
        source
        if not environment.get("PYTHONPATH")
        else source + os.pathsep + environment["PYTHONPATH"]
    )
    subprocess.run(
        [sys.executable, str(root / script), *arguments],
        cwd=root,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

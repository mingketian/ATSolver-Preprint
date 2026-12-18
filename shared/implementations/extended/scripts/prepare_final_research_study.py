#!/usr/bin/env python3
"""Generate current-hash, multi-repetition candidates for the complete study."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from agentic_solver.cli.snapshot_formal_implementation import (
    current_implementation_snapshot,
)
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import FinalStudySpec
from agentic_solver.formal_protocol.feedback_study_assets import (
    build_rq2_feedback_source_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_plan_binding import (
    build_native_driver_binding,
    native_driver_binding_from_plan,
)
from agentic_solver.formal_protocol.population import (
    build_feedback_study_population_candidate,
    build_rag_study_population_candidate,
    formal_population_identity_sha256,
)
from agentic_solver.formal_protocol.rag_study_assets import (
    build_rag_corpus_template_plan,
)


DEFAULT_BASE = Path(
    "configs/formal_protocol/final_native_study"
)
# The paper's primary population is the outcome-blind 628-contract lineage
# (S 454 / M 140 / Q 34). The superseded S450/M140/Q30 files are the post-hoc
# curated view and remain only for compatibility reporting. Defaulting to them
# silently regenerated the wrong study, so every default below names the
# outcome-blind lineage and the curated view must be requested explicitly.
DEFAULT_LINEAGE = DEFAULT_BASE / "confirmatory_outcome_blind_454_140_34"
DEFAULT_POPULATION = DEFAULT_LINEAGE / "population_manifest.candidate.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, required=True)
    # Three registered provider repetitions. Section 3.9 of the paper
    # obtains confidence intervals from a hierarchical bootstrap that
    # resamples provenance groups, then workloads within groups, then
    # stochastic repetitions within workloads. With a single repetition the
    # innermost level has nothing to resample and that procedure cannot be
    # run at all.
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--provider-timeout-sec", type=float, default=90.0)
    parser.add_argument(
        "--benchmark-evidence-tier",
        choices=("confirmatory_outcome_blind", "secondary_posthoc_curated"),
        default="confirmatory_outcome_blind",
        help=(
            "provenance label propagated to every generated plan; this never "
            "changes or upgrades the source benchmark's evidence status"
        ),
    )
    parser.add_argument(
        "--template-plan",
        type=Path,
        default=DEFAULT_LINEAGE / "unified_benchmark.template.candidate.json",
    )
    parser.add_argument(
        "--rag-query-template",
        type=Path,
        default=DEFAULT_LINEAGE / "rag/native_rag_query_base.candidate.json",
    )
    parser.add_argument(
        "--rag-corpus-template",
        type=Path,
        default=DEFAULT_LINEAGE / "rag/native_rag_corpus_campaign.candidate.json",
    )
    parser.add_argument(
        "--native-binding-source-plan",
        type=Path,
        default=None,
        help=(
            "reuse a reviewed native binding only on an authoring host without "
            "the exact build receipts; formal Linux generation should use the "
            "current environment receipts instead"
        ),
    )
    parser.add_argument(
        "--hypre-build-receipt",
        type=Path,
        default=Path(
            ".hypre-native-deps/install/autopcg/bin/"
            "autopcg-hypre-native-solver.receipt.json"
        ),
    )
    parser.add_argument(
        "--superlu-build-receipt",
        type=Path,
        default=Path(
            ".native-deps/install/autopcg/bin/"
            "autopcg-superlu-serial-session.receipt.json"
        ),
    )
    parser.add_argument(
        "--population",
        type=Path,
        default=DEFAULT_POPULATION,
    )
    parser.add_argument(
        "--study-blueprint",
        type=Path,
        default=Path("study/four_contributions_v3/STUDY_SPEC.json"),
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    output = _resolve(root, args.output_root)
    if output.exists():
        raise SystemExit("candidate output root already exists; preserve it and choose a new path")
    output.mkdir(parents=True)
    core = output / "core_systems"
    rag = output / "rag"
    sensitivity = output / "sensitivity"
    mechanisms = output / "mechanisms"
    compatibility = output / "compatibility"
    rag.mkdir(parents=True)
    mechanisms.mkdir(parents=True)
    snapshot = current_implementation_snapshot(label="final-research-study-candidates")
    protocol_sha256 = str(snapshot["snapshot_sha256"])
    (output / "implementation_snapshot.candidate.json").write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    study_population = build_rag_study_population_candidate(
        base_population=json.loads(
            _resolve(root, args.population).read_text(encoding="utf-8")
        ),
        repo_root=root,
    )
    study_population_path = output / "population_manifest.with_rag.candidate.json"
    study_population_path.write_text(
        json.dumps(study_population, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    feedback_population = build_feedback_study_population_candidate(
        base_population=json.loads(
            _resolve(root, args.population).read_text(encoding="utf-8")
        ),
        repo_root=root,
    )
    feedback_population_path = (
        mechanisms / "population_manifest.feedback_sources.candidate.json"
    )
    feedback_population_path.write_text(
        json.dumps(feedback_population, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    native_binding = (
        native_driver_binding_from_plan(
            _resolve(root, args.native_binding_source_plan)
        )
        if args.native_binding_source_plan is not None
        else build_native_driver_binding(
            _resolve(root, args.hypre_build_receipt),
            _resolve(root, args.superlu_build_receipt),
        )
    )
    rag_corpus_template = build_rag_corpus_template_plan(
        population=study_population,
        donor_plan=load_campaign_plan(
            _resolve(root, args.rag_corpus_template), require_frozen=False
        ),
        protocol_sha256=protocol_sha256,
        provider_repetition_labels=list(args.seeds),
        native_driver_binding=native_binding,
    )
    rag_corpus_template_path = rag / "native_rag_corpus_template.candidate.json"
    rag_corpus_template_path.write_text(
        rag_corpus_template.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    native_binding_args = (
        [
            "--native-binding-source-plan",
            str(_resolve(root, args.native_binding_source_plan)),
        ]
        if args.native_binding_source_plan is not None
        else [
            "--hypre-build-receipt",
            str(_resolve(root, args.hypre_build_receipt)),
            "--superlu-build-receipt",
            str(_resolve(root, args.superlu_build_receipt)),
        ]
    )
    _run(
        [
            sys.executable,
            str(root / "scripts/build_final_core_comparison_plans.py"),
            "--template-plan",
            str(_resolve(root, args.template_plan)),
            "--output-dir",
            str(core),
            "--rag-output-dir",
            str(rag),
            "--rag-query-template-plan",
            str(_resolve(root, args.rag_query_template)),
            "--rag-corpus-template-plan",
            str(rag_corpus_template_path),
            "--sensitivity-output-dir",
            str(sensitivity),
            "--implementation-sha256",
            protocol_sha256,
            "--protocol-sha256",
            protocol_sha256,
            "--benchmark-evidence-tier",
            args.benchmark_evidence_tier,
            *native_binding_args,
            "--provider-timeout-sec",
            str(args.provider_timeout_sec),
            "--seeds",
            *[str(seed) for seed in args.seeds],
        ],
        root,
    )
    rq2_feedback_source = build_rq2_feedback_source_plan(
        population=feedback_population,
        donor_plan=load_campaign_plan(
            core / "atsolver.candidate.json",
            require_frozen=False,
        ),
        protocol_sha256=protocol_sha256,
        provider_repetition_labels=list(args.seeds),
    )
    rq2_feedback_source_path = mechanisms / "rq2_feedback_source.candidate.json"
    rq2_feedback_source_path.write_text(
        rq2_feedback_source.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    _run(
        [
            sys.executable,
            str(root / "scripts/build_final_mechanism_plans.py"),
            "--template-plan",
            str(_resolve(root, args.template_plan)),
            "--native-base-plan",
            str(core / "atsolver.candidate.json"),
            "--output-dir",
            str(mechanisms),
            "--implementation-sha256",
            protocol_sha256,
        ],
        root,
    )
    _validate_study_population(
        rag_population=study_population_path,
        feedback_population=feedback_population_path,
        rag_corpus_plan=rag / "native_rag_corpus_campaign.candidate.json",
        rq2_feedback_source_plan=rq2_feedback_source_path,
        rq3_development_population=mechanisms / "rq3_m_development_population.json",
        rq3_development_source_plan=(
            mechanisms / "rq3_m_development_source.candidate.json"
        ),
    )
    _build_compatibility_candidates(
        root=root,
        output=compatibility,
        native_base_plan=core / "atsolver.candidate.json",
        protocol_sha256=protocol_sha256,
        seeds=list(args.seeds),
    )
    generated_spec = _generated_spec(
        blueprint=FinalStudySpec.model_validate_json(
            _resolve(root, args.study_blueprint).read_text(encoding="utf-8")
        ),
        root=root,
        output=output,
        population=study_population_path,
        feedback_population=feedback_population_path,
        seeds=args.seeds,
    )
    spec_path = output / "STUDY_SPEC.candidate.json"
    spec_path.write_text(
        generated_spec.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    _validate_generated_plans(generated_spec, root=root, protocol_sha256=protocol_sha256)
    preparation_index = {
        "schema_version": "atsolver-final-research-preparation-index-v1",
        "status": "candidates_generated_require_review_binding_and_atomic_freeze",
        "implementation_sha256": protocol_sha256,
        "provider_repetition_labels": list(args.seeds),
        "benchmark_evidence_tier": args.benchmark_evidence_tier,
        "bootstrap_samples": generated_spec.bootstrap_samples,
        "population_manifest": str(study_population_path),
        "population_manifest_sha256": formal_population_identity_sha256(
            study_population
        ),
        "rq2_feedback_population_manifest": str(feedback_population_path),
        "rq2_feedback_population_manifest_sha256": (
            formal_population_identity_sha256(feedback_population)
        ),
        "study_spec": str(spec_path),
        "study_spec_sha256": canonical_sha256(
            generated_spec.model_dump(mode="json")
        ),
        "core_plan_index": str(core / "PLAN_INDEX.json"),
        "mechanism_plan_index": str(mechanisms / "PLAN_INDEX.json"),
        "compatibility_plan_index": str(compatibility / "PLAN_INDEX.json"),
        "sensitivity_plan_index": str(sensitivity / "SENSITIVITY_INDEX.json"),
        "rag_corpus_plan": str(
            rag / "native_rag_corpus_campaign.candidate.json"
        ),
        "rq2_feedback_source_plan": str(rq2_feedback_source_path),
        "rq3_m_control_source_plan": str(
            mechanisms / "rq3_m_development_source.candidate.json"
        ),
        "rq3_m_control_population": str(
            mechanisms / "rq3_m_development_population.json"
        ),
        "rag_query_base_plan": str(rag / "native_rag_query_base.candidate.json"),
    }
    (output / "PREPARATION_INDEX.json").write_text(
        json.dumps(preparation_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(preparation_index, sort_keys=True)
    )
    return 0


def _generated_spec(
    *,
    blueprint: FinalStudySpec,
    root: Path,
    output: Path,
    population: Path,
    feedback_population: Path,
    seeds: list[int],
) -> FinalStudySpec:
    benchmark_plan = load_campaign_plan(
        output / "core_systems/all_seven_systems.candidate.json",
        require_frozen=False,
    )
    regime_counts = Counter(
        str(item.workload.contract.regime) for item in benchmark_plan.workloads
    )
    if set(regime_counts) != {"S", "M", "Q"}:
        raise ValueError(f"generated benchmark regime drift: {dict(regime_counts)}")
    updates = {}
    for job in blueprint.jobs:
        plan: Path | None = None
        if job.job_id.startswith("core_"):
            plan = (
                output
                / "core_systems"
                / f"{job.job_id.removeprefix('core_')}.candidate.json"
            )
        elif job.job_id == "ablation_independent_best_of_total_calls":
            plan = output / "core_systems/independent_best_of_total_calls_ablation.candidate.json"
        elif job.job_id == "sensitivity_rq1_budget_2":
            plan = output / "mechanisms/rq1_budget_sensitivity_b2.candidate.json"
        elif job.job_id == "sensitivity_rq1_budget_8":
            plan = output / "mechanisms/rq1_budget_sensitivity_b8.candidate.json"
        elif job.job_id.startswith("mechanism_"):
            names = {
                "mechanism_rq1_matched_feedback": "rq1_matched_feedback",
                "mechanism_rq2_fixed_parent": "rq2_fixed_parent_template",
                "mechanism_rq3_m_amortization": "rq3_m_native_amortization",
                "mechanism_rq3_q_lifecycle": "rq3_q_native_lifecycle",
                "mechanism_rq3_q_policy_transition": "rq3_q_policy_transition",
            }
            plan = output / "mechanisms" / f"{names[job.job_id]}.candidate.json"
        elif job.job_id == "rag_corpus":
            plan = output / "rag/native_rag_corpus_campaign.candidate.json"
        elif job.job_id == "rq2_feedback_bank_source":
            plan = output / "mechanisms/rq2_feedback_source.candidate.json"
        elif job.job_id == "rq3_m_control_calibration":
            plan = output / "mechanisms/rq3_m_development_source.candidate.json"
        elif job.job_id == "rag_rq4_off_vs_compatible":
            plan = output / "rag/native_rag_query_base.candidate.json"
        elif job.job_id.startswith("sensitivity_"):
            plan = output / "sensitivity" / f"{job.job_id.removeprefix('sensitivity_')}.candidate.json"
        elif job.job_id.startswith("compatibility_"):
            plans = {
                "compatibility_external_stress_64": (
                    "compatibility/external_stress/"
                    "external_stress_campaign_plan.candidate.json"
                ),
                "compatibility_mathematical_screening_12": (
                    "compatibility/mathematical_screening/"
                    "formal_screening_plan.candidate.json"
                ),
                "compatibility_paper320": (
                    "compatibility/paper320/"
                    "paper320_compatibility_campaign_plan.candidate.json"
                ),
                "compatibility_legacy167": "compatibility/legacy167.candidate.json",
            }
            plan = output / plans[job.job_id]
        if plan is not None:
            update = {
                "candidate_plan": _path_for_spec(plan, root),
                "frozen_plan": None,
                "population_manifest": _path_for_spec(population, root),
            }
            compatibility_populations = {
                "compatibility_external_stress_64": (
                    output
                    / "compatibility/external_stress/"
                    "external_stress_population.candidate.json"
                ),
                "compatibility_mathematical_screening_12": (
                    output
                    / "compatibility/mathematical_screening/"
                    "formal_screening_population.candidate.json"
                ),
                "compatibility_paper320": (
                    output
                    / "compatibility/paper320/"
                    "paper320_population.candidate.json"
                ),
                "compatibility_legacy167": (
                    root
                    / "configs/formal_protocol/completion_candidate_20260814/"
                    "unified_sm_q_population.candidate.json"
                ),
            }
            if job.job_id in compatibility_populations:
                update["population_manifest"] = _path_for_spec(
                    compatibility_populations[job.job_id], root
                )
            if job.job_id == "rag_corpus":
                update["blocked_reason"] = None
            if job.job_id == "rq2_feedback_bank_source":
                update["blocked_reason"] = None
                update["population_manifest"] = _path_for_spec(
                    feedback_population, root
                )
            if job.job_id == "rq3_m_control_calibration":
                update["blocked_reason"] = None
                update["population_manifest"] = _path_for_spec(
                    output / "mechanisms/rq3_m_development_population.json",
                    root,
                )
            if job.stage == "compatibility":
                update["blocked_reason"] = None
            updates[job.job_id] = job.model_copy(update=update)
    jobs = [updates.get(job.job_id, job) for job in blueprint.jobs]
    return blueprint.model_copy(
        update={
            "study_id": f"{blueprint.study_id}-{output.name}",
            "spec_role": "generated_execution_spec",
            "primary_population": _path_for_spec(population, root),
            "primary_regime_counts": {
                "S": regime_counts["S"],
                "M": regime_counts["M"],
            },
            "secondary_regime_counts": {"Q": regime_counts["Q"]},
            "provider_repetition_labels": list(seeds),
            "jobs": jobs,
        }
    )


def _validate_generated_plans(
    spec: FinalStudySpec, *, root: Path, protocol_sha256: str
) -> None:
    for job in spec.jobs:
        if job.candidate_plan is None:
            continue
        plan = load_campaign_plan(root / job.candidate_plan, require_frozen=False)
        if plan.protocol_sha256 != protocol_sha256:
            raise ValueError(f"generated plan hash drift: {job.job_id}")
        if list(plan.seeds) != spec.provider_repetition_labels:
            raise ValueError(f"generated plan repetition drift: {job.job_id}")


def _build_compatibility_candidates(
    *,
    root: Path,
    output: Path,
    native_base_plan: Path,
    protocol_sha256: str,
    seeds: list[int],
) -> None:
    """Regenerate appendix tiers without merging them into primary evidence."""
    base_plan = load_campaign_plan(native_base_plan, require_frozen=False)
    provider = base_plan.provider
    seed_csv = ",".join(str(seed) for seed in seeds)
    external = output / "external_stress"
    screening = output / "mathematical_screening"
    paper320 = output / "paper320"
    output.mkdir(parents=True, exist_ok=True)

    provider_args = [
        "--model-id",
        provider.model_id,
        "--provider-transport",
        provider.transport,
        "--temperature",
        str(provider.temperature),
        "--max-completion-tokens",
        str(provider.max_completion_tokens),
        "--provider-timeout-sec",
        str(provider.timeout_sec),
        "--input-price-per-million-usd",
        str(provider.input_price_per_million_usd),
        "--output-price-per-million-usd",
        str(provider.output_price_per_million_usd),
        "--cache-read-price-per-million-usd",
        str(provider.cache_read_price_per_million_usd),
        "--cache-creation-price-per-million-usd",
        str(provider.cache_creation_price_per_million_usd),
        "--pricing-source",
        str(provider.pricing_source),
    ]
    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.build_external_stress_appendix_plan",
            "--registry",
            str(
                root
                / "configs/formal_protocol/completion_external_stress_candidate_20260814/"
                "external_stress_registry.frozen.json"
            ),
            "--output-dir",
            str(external),
            "--protocol-sha256",
            protocol_sha256,
            "--seeds",
            seed_csv,
            *provider_args,
        ],
        root,
    )
    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.build_formal_screening_plan",
            "--base-plan",
            str(native_base_plan),
            "--output",
            str(screening / "formal_screening_plan.candidate.json"),
            "--population-output",
            str(screening / "formal_screening_population.candidate.json"),
        ],
        root,
    )
    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.build_paper320_compatibility_plan",
            "--base-plan",
            str(native_base_plan),
            "--source-manifest",
            str(root / "data/metadata/paper320_workload_manifest.json"),
            "--output-dir",
            str(paper320),
        ],
        root,
    )
    legacy = output / "legacy167.candidate.json"
    legacy_command = [
            sys.executable,
            "-m",
            "agentic_solver.cli.build_legacy_167_development_plan",
            "--output",
            str(legacy),
            "--protocol-sha256",
            protocol_sha256,
            "--provider",
            provider.provider,
            "--seeds",
            seed_csv,
            "--horizon",
            str(base_plan.horizon),
            "--worker-timeout-sec",
            str(base_plan.worker_timeout_sec),
            *provider_args,
        ]
    _run(legacy_command, root)
    index = {
        "schema_version": "atsolver-compatibility-plan-index-v1",
        "evidence_boundary": (
            "appendix and historical tiers remain separate from confirmatory evidence"
        ),
        "protocol_sha256": protocol_sha256,
        "provider_repetition_labels": seeds,
        "plans": {
            "external_stress_64": str(
                external / "external_stress_campaign_plan.candidate.json"
            ),
            "mathematical_screening_12": str(
                screening / "formal_screening_plan.candidate.json"
            ),
            "paper320": str(
                paper320 / "paper320_compatibility_campaign_plan.candidate.json"
            ),
            "legacy167": str(legacy),
        },
    }
    (output / "PLAN_INDEX.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _validate_study_population(
    *,
    rag_population: Path,
    feedback_population: Path,
    rag_corpus_plan: Path,
    rq2_feedback_source_plan: Path,
    rq3_development_population: Path | None = None,
    rq3_development_source_plan: Path | None = None,
) -> None:
    payload = json.loads(rag_population.read_text(encoding="utf-8"))
    split_counts = payload.get("split_counts") or {}
    formal_evaluation_row_count = split_counts.get("formal_evaluation")
    if not isinstance(formal_evaluation_row_count, int) or formal_evaluation_row_count <= 0:
        raise ValueError("study population must preserve a nonempty evaluation split")
    if split_counts.get("experience_corpus") != 51:
        raise ValueError("study population must contain the 51 disjoint corpus rows")
    rows = {
        str(row["benchmark_spec_sha256"]): row for row in payload.get("rows", [])
    }
    plan = load_campaign_plan(rag_corpus_plan, require_frozen=False)
    requested = {
        provenance
        for workload in plan.workloads
        for provenance in workload.workload.provenance_sha256s
    }
    if len(requested) != 51 or any(
        provenance not in rows or rows[provenance].get("split") != "experience_corpus"
        for provenance in requested
    ):
        raise ValueError(
            "RAG corpus plan is not exactly bound to 51 experience_corpus rows"
        )
    evaluation_blocks = {
        str(row["split_group"])
        for row in rows.values()
        if row.get("split") == "formal_evaluation"
    }
    corpus_blocks = {str(rows[provenance]["split_group"]) for provenance in requested}
    if evaluation_blocks & corpus_blocks:
        raise ValueError("RAG corpus and evaluation split groups overlap")
    feedback_payload = json.loads(
        feedback_population.read_text(encoding="utf-8")
    )
    feedback_rows = {
        str(row["benchmark_spec_sha256"]): row
        for row in feedback_payload.get("rows", [])
    }
    feedback_formal_evaluation_row_count = (
        feedback_payload.get("split_counts") or {}
    ).get("formal_evaluation")
    if feedback_formal_evaluation_row_count != formal_evaluation_row_count:
        raise ValueError(
            "RQ2 feedback and RAG populations must preserve the same evaluation rows"
        )
    if (
        (feedback_payload.get("split_counts") or {}).get(
            "development_feedback_source"
        )
        != 51
    ):
        raise ValueError("RQ2 feedback population must contain 51 source rows")
    feedback_plan = load_campaign_plan(
        rq2_feedback_source_plan,
        require_frozen=False,
    )
    feedback_requested = {
        provenance
        for workload in feedback_plan.workloads
        for provenance in workload.workload.provenance_sha256s
    }
    if len(feedback_requested) != 51 or any(
        provenance not in feedback_rows
        or feedback_rows[provenance].get("split")
        != "development_feedback_source"
        for provenance in feedback_requested
    ):
        raise ValueError(
            "RQ2 feedback source must bind exactly its independent 51-row panel"
        )
    feedback_evaluation_blocks = {
        str(row["split_group"])
        for row in feedback_rows.values()
        if row.get("split") == "formal_evaluation"
    }
    feedback_source_blocks = {
        str(feedback_rows[provenance]["split_group"])
        for provenance in feedback_requested
    }
    if feedback_evaluation_blocks & feedback_source_blocks:
        raise ValueError("RQ2 feedback source and evaluation split groups overlap")
    if feedback_plan.evaluation_panel.get("retrieval_card_promotion_allowed") is not False:
        raise ValueError("RQ2 feedback source must prohibit retrieval-card promotion")
    corpus_matrices = {str(rows[provenance]["matrix_sha256"]) for provenance in requested}
    feedback_matrices = {
        str(feedback_rows[provenance]["matrix_sha256"])
        for provenance in feedback_requested
    }
    if requested & feedback_requested:
        raise ValueError("RAG and RQ2 source provenance overlap")
    if corpus_matrices & feedback_matrices:
        raise ValueError("RAG and RQ2 source matrices overlap")
    if rq3_development_population is None and rq3_development_source_plan is None:
        return
    if rq3_development_population is None or rq3_development_source_plan is None:
        raise ValueError("RQ3-M population and source plan must be supplied together")
    rq3_payload = json.loads(
        rq3_development_population.read_text(encoding="utf-8")
    )
    if rq3_payload.get("formal_evaluation_overlap_allowed") is not False:
        raise ValueError("RQ3-M development population must prohibit evaluation overlap")
    rq3_row_list = list(rq3_payload.get("rows", []))
    rq3_rows = {
        str(row["benchmark_spec_sha256"]): row
        for row in rq3_row_list
    }
    if len(rq3_row_list) != 60 or any(
        row.get("split") != "development" for row in rq3_row_list
    ):
        raise ValueError("RQ3-M development population must contain 60 development rows")
    rq3_plan = load_campaign_plan(
        rq3_development_source_plan,
        require_frozen=False,
    )
    rq3_requested = {
        provenance
        for workload in rq3_plan.workloads
        for provenance in workload.workload.provenance_sha256s
    }
    if rq3_requested != set(rq3_rows):
        raise ValueError("RQ3-M development plan does not exactly bind its population")
    evaluation_provenance = {
        provenance
        for provenance, row in rows.items()
        if row.get("split") == "formal_evaluation"
    }
    evaluation_families = {
        str(row["family_group"])
        for row in rows.values()
        if row.get("split") == "formal_evaluation"
    }
    source_sets = {
        "rag": requested,
        "rq2": feedback_requested,
        "rq3_m": rq3_requested,
    }
    source_families = {
        "rag": {str(rows[value]["family_group"]) for value in requested},
        "rq2": {
            str(feedback_rows[value]["family_group"])
            for value in feedback_requested
        },
        "rq3_m": {str(rq3_rows[value]["family_group"]) for value in rq3_requested},
    }
    for name, values in source_sets.items():
        if values & evaluation_provenance:
            raise ValueError(f"{name} source provenance overlaps formal evaluation")
        if source_families[name] & evaluation_families:
            raise ValueError(f"{name} source family overlaps formal evaluation")
    source_names = sorted(source_sets)
    for index, left in enumerate(source_names):
        for right in source_names[index + 1 :]:
            if source_sets[left] & source_sets[right]:
                raise ValueError(f"{left} and {right} source provenance overlap")


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _path_for_spec(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _run(command: list[str], root: Path) -> None:
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    raise SystemExit(main())

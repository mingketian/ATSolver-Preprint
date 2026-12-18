#!/usr/bin/env python3
"""Turn the advisor's population manifest into a base campaign plan.

The existing plan chain derives everything from one 628-workload base plan, so
a new population needs its own base before any contribution plan can bind to it.
This builds that base from ``research_v1.population.candidate.json``.

Three things have to survive the conversion or the analysis is wrong. Each
row's ``declared_contract`` becomes the workload contract, because the advisor
probed the tolerance and memory limit against measured peaks and a substituted
default would break the correspondence. ``family_id`` becomes the provenance
group the bootstrap resamples. And the SuiteSparse rows point at the fetched
``.mat`` files with their recorded digests, so a plan cannot silently run
against a different copy of a matrix than the one that was checksummed.

The one field not carried over is the budget pair. The population declares
6/6, but the study never runs an arm at it: every arm is given the horizon as
its budget so the comparison is between policies at equal charged slots. The
advisor's runner does the same rewrite in ``_with_budget``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.cli.snapshot_formal_implementation import (
    current_implementation_snapshot,
)
from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_plan_binding import (
    build_native_driver_binding,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.schemas import (
    FormalProviderPlan,
    FormalWorkload,
    WorkloadContract,
    FormalWorkloadPlan,
)
from agentic_solver.benchmark.cases import BenchmarkCaseSpec

SUITESPARSE_LICENSE_NOTES = (
    "SuiteSparse Matrix Collection matrix. Preserve the SuiteSparse citation, "
    "the matrix metadata, and any matrix-specific citation notes."
)

OPENAI_GPT_56_TERRA_PRICING_SOURCE = (
    "OpenAI GPT-5.6 Terra model page, https://developers.openai.com/api/docs/models/compare, "
    "accessed 2026-09-15"
)

ADVISOR_NATIVE_BACKENDS = (
    "hypre_native_session",
    "superlu_serial_session",
)
ADVISOR_NATIVE_SOLVERS = (
    "pcg",
    "gmres",
    "fgmres",
    "bicgstab",
    "direct",
)
ADVISOR_NATIVE_PRECONDITIONERS = (
    "none",
    "amg",
    "ilu",
    "fsai",
)


def _openai_provider(template: FormalProviderPlan) -> FormalProviderPlan:
    """The one live provider configuration used by the finalized study."""

    return FormalProviderPlan(
        provider="openai",
        model_id="gpt-5.6-terra",
        transport="openai_chat",
        # GPT-5.6 reasoning models reject legacy sampling controls.
        temperature=None,
        effort="medium",
        max_completion_tokens=8192,
        timeout_sec=template.timeout_sec,
        input_price_per_million_usd=2.0,
        output_price_per_million_usd=12.0,
        cache_read_price_per_million_usd=0.2,
        cache_creation_price_per_million_usd=None,
        pricing_source=OPENAI_GPT_56_TERRA_PRICING_SOURCE,
        request_seed_supported=False,
        retry_policy=template.retry_policy,
    )


def _evaluation_panel(
    *,
    template,
    population: dict,
    horizon: int,
    best_of_n_width: int,
    implementation_sha256: str,
    native_binding: dict | None = None,
) -> dict:
    """Build advisor metadata from scratch so no 628-panel claim leaks in."""

    native_binding = native_binding or dict(
        template.evaluation_panel.get("native_driver_binding") or {}
    )
    if not native_binding:
        raise ValueError("template plan has no native_driver_binding to preserve")
    population_sha256 = str(population.get("candidate_sha256") or "")
    if population_sha256 != canonical_sha256(
        {key: value for key, value in population.items() if key != "candidate_sha256"}
    ):
        raise ValueError("advisor population candidate_sha256 does not verify")
    seeded = template.seeded_repair_protocol.model_copy(
        update={
            "initial_width": best_of_n_width,
            "frontier_width": min(
                template.seeded_repair_protocol.frontier_width,
                best_of_n_width,
            ),
        }
    )
    research_population = set(population["split_counts"]) == {"main"}
    return {
        "benchmark_id": (
            "advisor-research-v1-35"
            if research_population
            else "advisor-development-v1-7"
        ),
        "benchmark_evidence_tier": (
            "teacher_screened_primary_population"
            if research_population
            else "teacher_development_experience_source_only"
        ),
        "source_population_evidence_tier": (
            "teacher_development_at_selection_time"
            if research_population
            else "teacher_development_only"
        ),
        "intended_execution_evidence_tier": (
            "formal_evaluation_after_review_and_freeze"
            if research_population
            else "development_or_experience_corpus_never_efficacy"
        ),
        "population_selection_mode": (
            "teacher_native_probe_outcome_stratified_before_current_controller_evaluation"
            if research_population
            else "teacher_development_generators"
        ),
        "claim_eligibility": (
            "eligible_after_linux_reprobe_approval_freeze_and_postflight"
            if research_population
            else "never_claim_bearing_experience_source_only"
        ),
        "comparison_protocol": "advisor_research_v1_base",
        "population_id": str(population["population_id"]),
        "population_candidate_sha256": population_sha256,
        "population_workload_count": int(population["case_count"]),
        "population_family_group_count": int(population["family_group_count"]),
        "population_generator_counts": dict(population["generator_counts"]),
        "population_split_counts": dict(population["split_counts"]),
        "classification": ["S"],
        "candidate_budget_per_arm": horizon,
        "best_of_n_width": best_of_n_width,
        "seeded_repair_protocol": seeded.model_dump(mode="json"),
        "provider_sampling_policy": (
            "openai_gpt_5_6_terra_temperature_omitted_reasoning_effort_medium"
        ),
        "provider_reasoning_effort": "medium",
        "execution_platform": "autopcg_native_v1",
        "native_driver_binding": native_binding,
        "formal_native_resources_required": True,
        "resource_contract": "linux_cgroup_v2_kernel_enforced",
        "no_hidden_rescue": True,
        "incumbent_noise_margin_policy": "disabled_zero",
        "active_agent_arms": {},
        "supporting_reference_arms": [],
        "supporting_feedback_arms": [],
        "result_pooling_rule": (
            "advisor_35_only_never_pool_with_legacy_628_or_non_native_results"
            if research_population
            else "development_only_never_pool_with_evaluation_results"
        ),
        "legacy_628_population_role": "historical_protocol_reference_only",
        "implementation_sha256": implementation_sha256,
        "sensitivity_design": {
            "design": "prespecified_one_factor_at_a_time_separate_plans",
            "repair_slack": [2, horizon, 6],
            "best_of_n_width": [best_of_n_width, 6, 12],
            "frontier_width": [seeded.frontier_width, seeded.initial_width],
            "confirmatory_defaults": {
                "repair_slack": horizon,
                "best_of_n_width": best_of_n_width,
                "frontier_width": seeded.frontier_width,
            },
            "pooling_rule": "never_pool_sensitivity_with_confirmatory",
        },
    }


def _contract(row: dict, template: WorkloadContract, horizon: int) -> WorkloadContract:
    """One workload's contract, with the study's matched budget applied.

    The population declares a budget per row, but no arm ever runs at it: the
    comparison is between policies given the *same* number of charged slots, so
    the horizon is the budget. This mirrors ``_with_budget`` in the advisor's
    runner, which rewrites both budgets to the arm's horizon before a task is
    built, and it is why the declared 6/6 does not survive into a plan.
    """

    declared = row["declared_contract"]
    backend_versions = dict(template.capability_record.backend_versions)
    missing_versions = sorted(set(ADVISOR_NATIVE_BACKENDS) - set(backend_versions))
    if missing_versions:
        raise ValueError(
            "advisor native contract requires receipt-bound HYPRE and serial "
            f"SuperLU backends; missing versions: {missing_versions}"
        )
    capability_record = template.capability_record.model_copy(
        update={
            "available_components": list(ADVISOR_NATIVE_BACKENDS),
            "backend_versions": {
                backend: backend_versions[backend]
                for backend in ADVISOR_NATIVE_BACKENDS
            },
        }
    )
    fields = {
        "execution_platform": "autopcg_native_v1",
        "regime": declared["regime"],
        "system_count": 1,
        "rhs_count": row["rhs_protocol"]["count"],
        "target_tolerance": declared["relative_tolerance"],
        "proposal_budget": horizon,
        "trusted_execution_budget": horizon,
        "peak_memory_bytes": declared["peak_memory_bytes"],
        "per_action_timeout_sec": declared["per_action_timeout_sec"],
        "workload_deadline_sec": template.workload_deadline_sec,
        # The advisor runner's claim-bearing profile explicitly exposes both
        # receipt-bound native libraries.  Do not inherit the old HYPRE-only
        # action surface from the historical ATSolver template: doing so makes
        # the C3 direct/iterative resource transition structurally impossible.
        "available_backends": list(ADVISOR_NATIVE_BACKENDS),
        "admissible_solvers": list(ADVISOR_NATIVE_SOLVERS),
        "admissible_preconditioners": list(ADVISOR_NATIVE_PRECONDITIONERS),
        "allow_direct": True,
        "capability_record": capability_record,
    }
    provisional = template.model_copy(update={**fields, "contract_id": "pending"})
    # The id is a digest of the contract itself, so two workloads with identical
    # budgets share one contract cell and the grid stays countable.
    digest = canonical_sha256(
        json.loads(provisional.model_copy(update={"contract_id": ""}).model_dump_json())
    )
    return provisional.model_copy(update={"contract_id": f"native-contract::{digest}"})


def _case_spec(row: dict, checksums: dict[str, dict], matrix_root: str) -> BenchmarkCaseSpec:
    workload_id = row["workload_id"]
    if row["generator"] == "matrix_market":
        group, name = row["family_group"].removeprefix("suitesparse:").split("/", 1)
        entry = checksums.get(f"{group}/{name}", {})
        return BenchmarkCaseSpec(
            case_id=workload_id,
            generator="matrix_market",
            params={
                "matrix_path": f"{matrix_root}/{entry.get('relative_path', f'mat/{group}/{name}.mat')}",
                "file_sha256": entry.get("sha256"),
                "source_kind": "suite_sparse",
                "source_uri": row["source_uri"],
                "license_id": row["license_id"],
                "license_notes": SUITESPARSE_LICENSE_NOTES,
                "rhs_protocol": row["rhs_protocol"]["construction"],
                "rhs_seed": row["rhs_protocol"]["seed"],
                "metadata": {
                    "family": f"{group}/{name}",
                    "is_spd": row.get("posdef"),
                    "matrix_origin": "suitesparse_probed_research_v1",
                    "source": "suitesparse",
                    "notes": row.get("suitesparse_kind"),
                },
            },
        )
    if row["generator"] == "mfem_assembly":
        return BenchmarkCaseSpec(
            case_id=workload_id,
            generator="mfem_assembly",
            params={
                "family": row["mfem_family"],
                "cells": row["mfem_cells"],
                "source_kind": "generated_pde",
                "license_id": row["license_id"],
                "rhs_protocol": row["rhs_protocol"]["construction"],
                "rhs_seed": row["rhs_protocol"]["seed"],
                "expected_file_sha256s": {
                    key: str((row.get("prepared_input") or {})[key])
                    for key in (
                        "matrix_sha256",
                        "rhs_sha256",
                        "metadata_sha256",
                    )
                    if key in (row.get("prepared_input") or {})
                },
                "metadata": {
                    "family": f"mfem/{row['mfem_family']}",
                    "matrix_origin": f"mfem_{row['mfem_family']}_cells{row['mfem_cells']}",
                    "source": "mfem",
                },
            },
        )
    advisor_generators = {
        "scaledspd": "advisor_scaledspd",
        "saddlepoint2d": "advisor_saddlepoint2d",
        "shiftedlap2d": "advisor_shiftedlap2d",
        "advdiff2d": "advisor_advdiff2d",
    }
    if row["generator"] in advisor_generators:
        return BenchmarkCaseSpec(
            case_id=workload_id,
            generator=advisor_generators[row["generator"]],
            params={
                **dict(row.get("generator_params") or {}),
                "rhs_protocol": row["rhs_protocol"]["construction"],
                "rhs_seed": row["rhs_protocol"]["seed"],
                "metadata": {
                    "family": row["family_id"],
                    "matrix_origin": f"advisor_{row['generator']}",
                    "source": "advisor_development_generator",
                },
            },
        )
    raise ValueError(f"{workload_id}: no case spec rule for generator {row['generator']!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--checksums", type=Path)
    parser.add_argument("--template-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix-root", default="data/matrices/advisor/research-v1")
    parser.add_argument("--plan-id", default="advisor-research-v1-base")
    parser.add_argument(
        "--purpose",
        choices=("formal_evaluation", "experience_corpus_build"),
        default="formal_evaluation",
    )
    # Best-of-N is matched to the horizon by design: N independent samples
    # against N sequential calls. The advisor's study runs both at 3, and
    # its budget check counts 35 x (1 + 1 + 5 arms x 3 repeats) = 595 runs
    # "at horizon 3", so these are the study's numbers rather than defaults.
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--best-of-n-width", type=int, default=3)
    parser.add_argument(
        "--hypre-build-receipt",
        type=Path,
        help="current Linux HYPRE receipt; must be paired with --superlu-build-receipt",
    )
    parser.add_argument(
        "--superlu-build-receipt",
        type=Path,
        help="current Linux serial SuperLU receipt; must be paired with --hypre-build-receipt",
    )
    args = parser.parse_args(argv)

    if (args.hypre_build_receipt is None) != (args.superlu_build_receipt is None):
        raise ValueError(
            "--hypre-build-receipt and --superlu-build-receipt must be supplied together"
        )

    population = json.loads(args.population.read_text(encoding="utf-8"))
    checksum_payload = (
        json.loads(args.checksums.read_text(encoding="utf-8"))
        if args.checksums is not None
        else {"matrices": []}
    )
    checksums = {
        f"{m['group']}/{m['name']}": m for m in checksum_payload["matrices"]
    }
    template = load_campaign_plan(args.template_plan, require_frozen=False)
    native_binding = (
        build_native_driver_binding(
            args.hypre_build_receipt, args.superlu_build_receipt
        )
        if args.hypre_build_receipt is not None
        else None
    )
    implementation_sha256 = current_implementation_snapshot(
        label="advisor-research-v1-plan-authoring"
    )["snapshot_sha256"]
    contract_template = template.workloads[0].workload.contract
    provider = _openai_provider(template.provider)

    workloads: list[FormalWorkloadPlan] = []
    for row in population["rows"]:
        spec = _case_spec(row, checksums, args.matrix_root)
        contract = _contract(row, contract_template, args.horizon)
        workloads.append(
            FormalWorkloadPlan(
                workload=FormalWorkload(
                    workload_id=row["workload_id"],
                    case_specs=[spec],
                    contract=contract,
                    rhs_seeds=[row["rhs_protocol"]["seed"]],
                    # family_id is the provenance group the bootstrap resamples
                    provenance_sha256s=[canonical_sha256({"family_id": row["family_id"]})],
                ),
                research_questions=["RQ1"],
            )
        )

    seeded = template.seeded_repair_protocol.model_copy(
        update={
            "initial_width": args.best_of_n_width,
            "frontier_width": min(
                template.seeded_repair_protocol.frontier_width,
                args.best_of_n_width,
            ),
        }
    )
    panel = _evaluation_panel(
        template=template,
        population=population,
        horizon=args.horizon,
        best_of_n_width=args.best_of_n_width,
        implementation_sha256=implementation_sha256,
        native_binding=native_binding,
    )
    if args.purpose == "experience_corpus_build":
        panel.update(
            {
                "comparison_protocol": "c4_experience_source_v1",
                "comparison_system_id": "c4_experience_source",
                "evidence_tier": "experience_corpus_source_only",
                "execution_readiness": "runnable_after_core_artifact_sealing",
                "eligible_arm_ids": ["structured_free_parent"],
                "online_updates_allowed": False,
            }
        )
    plan = bind_campaign_plan(
        template.model_copy(
            update={
                "plan_id": args.plan_id,
                "protocol_sha256": implementation_sha256,
                "provider": provider,
                "purpose": args.purpose,
                # The clean advisor study freezes three provider repetitions.
                # These are repeat/order seeds only; Gemini 3.8 request-level
                # seeds are unsupported and remain absent from every request.
                "seeds": [0, 1, 2],
                "workloads": workloads,
                "rq1_arms": (
                    ["structured_free_parent"]
                    if args.purpose == "experience_corpus_build"
                    else list(template.rq1_arms)
                ),
                "horizon": args.horizon,
                "best_of_n_width": args.best_of_n_width,
                "seeded_repair_protocol": seeded,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "advisor_research_v1_base",
            }
        )
    )
    atomic_write_json(args.output, json.loads(plan.model_dump_json()))

    contracts = {w.workload.contract.contract_id for w in plan.workloads}
    groups = {w.workload.provenance_sha256s[0] for w in plan.workloads}
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": plan.plan_sha256,
                "workloads": len(plan.workloads),
                "horizon": plan.horizon,
                "best_of_n_width": plan.best_of_n_width,
                "distinct_contract_cells": len(contracts),
                "provenance_groups": len(groups),
                "generators": sorted(
                    {w.workload.case_specs[0].generator for w in plan.workloads}
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

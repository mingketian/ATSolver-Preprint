#!/usr/bin/env python3
"""Build hash-bound draft plans for the core comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan, load_campaign_plan
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_protocol import (
    bind_workload_plan_to_native_platform,
)
from agentic_solver.formal_protocol.native_plan_binding import (
    build_native_driver_binding,
    native_driver_binding_from_plan,
)
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan, SeededRepairProtocol
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol


SYSTEMS = {
    "fixed_default": {
        "rq1": "package_default",
        "rq3_m": "package_default",
        "rq3_q": "package_default",
        "class": "baseline",
        "prompt_condition": "not_applicable",
    },
    "direct_one_shot": {
        "rq1": "one_shot",
        "rq3_m": "joint_one_shot",
        "rq3_q": "joint_one_shot",
        "class": "baseline",
        "prompt_condition": "direct",
    },
    "direct_best_of_n": {
        "rq1": "independent_best_of_n",
        "rq3_m": "joint_independent_best_of_n",
        "rq3_q": "joint_independent_best_of_n",
        "class": "baseline",
        "prompt_condition": "direct",
    },
    "expert_guided_one_shot": {
        "rq1": "one_shot",
        "rq3_m": "joint_one_shot",
        "rq3_q": "joint_one_shot",
        "class": "baseline",
        "prompt_condition": "expert_guided",
    },
    "expert_guided_best_of_n": {
        "rq1": "independent_best_of_n",
        "rq3_m": "joint_independent_best_of_n",
        "rq3_q": "joint_independent_best_of_n",
        "class": "baseline",
        "prompt_condition": "expert_guided",
    },
    "atsolver": {
        "rq1": "structured_free_parent",
        "rq3_m": "joint_structured",
        "rq3_q": "joint_structured",
        "class": "method",
        "prompt_condition": "expert_guided",
    },
    "best_of_n_seeded_atsolver": {
        "rq1": "best_of_n_seeded_atsolver",
        "rq3_m": "joint_seeded_atsolver",
        "rq3_q": "joint_seeded_atsolver",
        "class": "method",
        "prompt_condition": "expert_guided",
    },
}


def _portable_path(path: Path) -> str:
    """Use a repository-relative path when possible, without breaking temp runs."""

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rag-output-dir",
        type=Path,
        default=None,
        help="optional separate directory for the native RQ4 query-base candidate",
    )
    parser.add_argument(
        "--rag-query-template-plan",
        type=Path,
        default=None,
        help=(
            "optional evaluation-disjoint RQ4 query template; required when the "
            "core template contains no RQ4 workloads"
        ),
    )
    parser.add_argument(
        "--rag-corpus-template-plan",
        type=Path,
        default=None,
        help=(
            "optional experience-split corpus template; when supplied, emit the "
            "current-hash native corpus campaign beside the RQ4 query base"
        ),
    )
    parser.add_argument(
        "--sensitivity-output-dir",
        type=Path,
        default=None,
        help=(
            "optional directory for prespecified one-factor-at-a-time diagnostic "
            "plans over repair slack, Best-of-N width, and retained frontier width"
        ),
    )
    parser.add_argument("--implementation-sha256", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument(
        "--benchmark-evidence-tier",
        required=True,
        choices=(
            "confirmatory_outcome_blind",
            "secondary_posthoc_curated",
            "teacher_screened_primary_population",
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
        "--native-binding-source-plan",
        type=Path,
        default=None,
        help=(
            "reuse and revalidate the native-driver binding from an existing "
            "hash-bound plan when the bound Linux receipts are not present on "
            "the plan-authoring host"
        ),
    )
    # Contribution C1 specifies Best-of-3. The width is the matched-budget
    # comparator for the sequential arms, so changing it changes what the
    # primary RQ1 contrast is a comparison against.
    parser.add_argument("--best-of-n-width", type=int, default=3)
    parser.add_argument("--frontier-width", type=int, default=2)
    parser.add_argument("--repairs-per-branch", type=int, default=2)
    parser.add_argument(
        "--provider-timeout-sec",
        type=float,
        default=90.0,
        help="matched per-call provider timeout; must fit every end-to-end contract",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="optional staged seed subset; omitted means inherit the template",
    )
    args = parser.parse_args(argv)
    for name, value in {
        "implementation": args.implementation_sha256,
        "protocol": args.protocol_sha256,
    }.items():
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{name} SHA-256 must be canonical lowercase hex")

    template = load_campaign_plan(args.template_plan, require_frozen=False)
    if args.provider_timeout_sec <= 0.0:
        raise ValueError("--provider-timeout-sec must be positive")
    template = template.model_copy(
        update={
            "provider": template.provider.model_copy(
                update={"timeout_sec": args.provider_timeout_sec}
            ),
            "retiming_repeats": None,
        }
    )
    native_binding = (
        _native_driver_binding_from_plan(args.native_binding_source_plan)
        if args.native_binding_source_plan is not None
        else _native_driver_binding(
            args.hypre_build_receipt,
            args.superlu_build_receipt,
        )
    )
    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            raise ValueError("--seeds must be unique")
        template = template.model_copy(update={"seeds": list(args.seeds)})
    rag_template = template
    if args.rag_query_template_plan is not None:
        rag_template = load_campaign_plan(
            args.rag_query_template_plan,
            require_frozen=False,
        )
        rag_template = rag_template.model_copy(
            update={
                "provider": rag_template.provider.model_copy(
                    update={"timeout_sec": args.provider_timeout_sec}
                ),
                "seeds": (
                    list(args.seeds)
                    if args.seeds is not None
                    else list(rag_template.seeds)
                ),
            }
        )
    seeded = SeededRepairProtocol(
        initial_width=args.best_of_n_width,
        frontier_width=args.frontier_width,
        repairs_per_branch=args.repairs_per_branch,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rag_output_dir = args.rag_output_dir or args.output_dir
    generated: dict[str, str] = {}
    for system_id, spec in SYSTEMS.items():
        plan = _system_plan(
            template=template,
            system_id=system_id,
            spec=spec,
            implementation_sha256=args.implementation_sha256,
            protocol_sha256=args.protocol_sha256,
            seeded=seeded,
            native_binding=native_binding,
            benchmark_evidence_tier=args.benchmark_evidence_tier,
        )
        path = args.output_dir / f"{system_id}.candidate.json"
        path.write_text(
            json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        generated[system_id] = _portable_path(path)

    matched_calls_id = "independent_best_of_total_calls_ablation"
    matched_calls = _system_plan(
        template=template,
        system_id=matched_calls_id,
        spec={**SYSTEMS["expert_guided_best_of_n"], "class": "ablation"},
        implementation_sha256=args.implementation_sha256,
        protocol_sha256=args.protocol_sha256,
        seeded=seeded,
        native_binding=native_binding,
        best_of_n_width=seeded.proposals_per_unit,
        comparison_protocol="matched_call_ablation_v1",
        benchmark_evidence_tier=args.benchmark_evidence_tier,
    )
    matched_calls_path = args.output_dir / f"{matched_calls_id}.candidate.json"
    matched_calls_path.write_text(
        json.dumps(matched_calls.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    generated[matched_calls_id] = _portable_path(matched_calls_path)

    master = _master_plan(
        template=template,
        implementation_sha256=args.implementation_sha256,
        protocol_sha256=args.protocol_sha256,
        seeded=seeded,
        native_binding=native_binding,
        benchmark_evidence_tier=args.benchmark_evidence_tier,
    )
    master_path = args.output_dir / "all_seven_systems.candidate.json"
    master_path.write_text(
        json.dumps(master.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rag_base_path = None
    rag_corpus_path = None
    has_rag_queries = any(
        "RQ4" in item.research_questions for item in rag_template.workloads
    )
    if args.rag_corpus_template_plan is not None and not has_rag_queries:
        raise ValueError(
            "RAG corpus generation requires an RQ4 query template; pass "
            "--rag-query-template-plan when the core template has no RQ4 workloads"
        )
    if has_rag_queries:
        rag_base = _rag_query_base_plan(
            template=rag_template,
            implementation_sha256=args.implementation_sha256,
            protocol_sha256=args.protocol_sha256,
            seeded=seeded,
            native_binding=native_binding,
            benchmark_evidence_tier=args.benchmark_evidence_tier,
        )
        rag_output_dir.mkdir(parents=True, exist_ok=True)
        rag_base_path = rag_output_dir / "native_rag_query_base.candidate.json"
        rag_base_path.write_text(
            json.dumps(rag_base.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if args.rag_corpus_template_plan is not None:
            corpus_template = load_campaign_plan(
                args.rag_corpus_template_plan,
                require_frozen=False,
            )
            rag_corpus = _rag_corpus_plan(
                corpus_template=corpus_template,
                provider_template=rag_template,
                implementation_sha256=args.implementation_sha256,
                protocol_sha256=args.protocol_sha256,
                native_binding=native_binding,
                benchmark_evidence_tier=args.benchmark_evidence_tier,
            )
            rag_corpus_path = rag_output_dir / "native_rag_corpus_campaign.candidate.json"
            rag_corpus_path.write_text(
                json.dumps(rag_corpus.model_dump(mode="json"), indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
    index = {
        "schema_version": "atsolver-final-native-plan-index-v1",
        "status": "draft_requires_preflight_and_freeze",
        "template_plan": _portable_path(args.template_plan),
        "template_plan_sha256": _sha256_file(args.template_plan),
        "rag_query_template_plan": (
            _portable_path(args.rag_query_template_plan)
            if args.rag_query_template_plan is not None
            else None
        ),
        "rag_query_template_plan_sha256": (
            _sha256_file(args.rag_query_template_plan)
            if args.rag_query_template_plan is not None
            else None
        ),
        "implementation_sha256": args.implementation_sha256,
        "protocol_sha256": args.protocol_sha256,
        "benchmark_evidence_tier": args.benchmark_evidence_tier,
        "workload_count": len(_core_workloads(template, native_binding)),
        "regime_counts": _regime_counts(_core_workloads(template, native_binding)),
        "best_of_n_width": seeded.initial_width,
        "frontier_width": seeded.frontier_width,
        "repairs_per_branch": seeded.repairs_per_branch,
        "generated": generated,
        "master": _portable_path(master_path),
        "native_rag_query_base": (
            _portable_path(rag_base_path) if rag_base_path is not None else None
        ),
        "native_rag_corpus_campaign": (
            _portable_path(rag_corpus_path) if rag_corpus_path is not None else None
        ),
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "native_driver_binding": native_binding,
    }
    index["index_sha256"] = canonical_sha256({**index, "index_sha256": None})
    index_path = args.output_dir / "PLAN_INDEX.json"
    index_path.write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sensitivity_index = None
    if args.sensitivity_output_dir is not None:
        sensitivity_index = _build_sensitivity_plans(
            template=template,
            output_dir=args.sensitivity_output_dir,
            implementation_sha256=args.implementation_sha256,
            protocol_sha256=args.protocol_sha256,
            native_binding=native_binding,
            default_seeded=seeded,
            benchmark_evidence_tier=args.benchmark_evidence_tier,
        )
        index["sensitivity_index"] = sensitivity_index
        index["index_sha256"] = canonical_sha256({**index, "index_sha256": None})
        index_path.write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({**index, "index": str(index_path)}, sort_keys=True))
    return 0


def _build_sensitivity_plans(
    *,
    template: FormalCampaignPlan,
    output_dir: Path,
    implementation_sha256: str,
    protocol_sha256: str,
    native_binding: dict,
    default_seeded: SeededRepairProtocol,
    benchmark_evidence_tier: str,
) -> dict:
    """Build the prespecified OFAT diagnostic grid without changing core defaults."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    settings = sensitivity_settings(default_seeded)

    for axis, value, system_id, seeded, best_of_n_width in settings:
        variant_template = (
            template.model_copy(
                update={
                    "horizon": value,
                    "workloads": [
                        item.model_copy(
                            update={
                                "workload": item.workload.model_copy(
                                    update={
                                        "contract": _reidentified_budget_contract(
                                            item.workload.contract, value
                                        )
                                    }
                                )
                            }
                        )
                        for item in template.workloads
                    ],
                }
            )
            if axis == "repair_slack"
            else template
        )
        plan = _system_plan(
            template=variant_template,
            system_id=system_id,
            spec=SYSTEMS[system_id],
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
            seeded=seeded,
            native_binding=native_binding,
            best_of_n_width=best_of_n_width,
            comparison_protocol="native_sensitivity_ofat_v1",
            benchmark_evidence_tier=benchmark_evidence_tier,
        )
        variant_id = f"{axis}_{value}"
        panel = {
            **dict(plan.evaluation_panel),
            "evidence_tier": "diagnostic",
            "sensitivity_design": "prespecified_one_factor_at_a_time",
            "sensitivity_axis": axis,
            "sensitivity_value": value,
            "confirmatory_default": (
                (axis == "repair_slack" and value == template.horizon)
                or (
                    axis == "best_of_n_width"
                    and value == default_seeded.initial_width
                )
                or (
                    axis == "frontier_width"
                    and value == default_seeded.frontier_width
                )
            ),
            "result_pooling_rule": "never_pool_sensitivity_with_confirmatory",
        }
        plan = bind_campaign_plan(
            plan.model_copy(
                update={
                    "plan_id": f"final-native-sensitivity-{variant_id}",
                    "evaluation_panel": panel,
                    "artifact_bindings": None,
                    "plan_sha256": None,
                    "analysis_revision": "native_sensitivity_ofat_v1",
                }
            )
        )
        path = output_dir / f"{variant_id}.candidate.json"
        path.write_text(
            json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        generated[variant_id] = _portable_path(path)

    payload = {
        "schema_version": "atsolver-native-sensitivity-index-v1",
        "status": "draft_diagnostic_requires_preflight_and_freeze",
        "design": "prespecified_one_factor_at_a_time",
        "axes": {
            axis: sorted({value for a, value, *_ in settings if a == axis})
            for axis in ("repair_slack", "best_of_n_width", "frontier_width")
        },
        "defaults": {
            "repair_slack": template.horizon,
            "best_of_n_width": default_seeded.initial_width,
            "frontier_width": default_seeded.frontier_width,
            "repairs_per_branch": default_seeded.repairs_per_branch,
        },
        "workload_count_per_plan": len(_core_workloads(template, native_binding)),
        "implementation_sha256": implementation_sha256,
        "protocol_sha256": protocol_sha256,
        "benchmark_evidence_tier": benchmark_evidence_tier,
        "generated": generated,
        "pooling_rule": "diagnostic_only_never_select_confirmatory_setting_posthoc",
    }
    payload["index_sha256"] = canonical_sha256(
        {**payload, "index_sha256": None}
    )
    index_path = output_dir / "SENSITIVITY_INDEX.json"
    index_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"path": _portable_path(index_path), "sha256": payload["index_sha256"]}


def _reidentified_budget_contract(contract, budget: int):
    """Change both charged budgets and bind the resulting contract identity."""

    provisional = contract.model_copy(
        update={
            "contract_id": "pending-sensitivity-contract",
            "proposal_budget": budget,
            "trusted_execution_budget": budget,
        }
    )
    identity = json.loads(
        provisional.model_copy(update={"contract_id": ""}).model_dump_json()
    )
    return provisional.model_copy(
        update={"contract_id": f"native-contract::{canonical_sha256(identity)}"}
    )


def sensitivity_settings(
    default_seeded: SeededRepairProtocol | None = None,
) -> list[tuple[str, int, str, SeededRepairProtocol, int | None]]:
    """Return the frozen OFAT axes in deterministic execution order.

    Each axis brackets the confirmatory default rather than sitting beside it,
    so a reader can see which side of the default the result moves toward. The
    default is R=3, N=3, K=2, which is what fixes the values below:

    * ``repair_slack`` is the horizon with N held at the default. Two is the
      smallest slack on which sequential feedback exists at all -- one parent
      and one child -- and six is the budget the population itself declares,
      which makes the upper point a stated operating condition rather than an
      arbitrary doubling.
    * ``best_of_n_width`` moves only upward. At the default the comparison is
      matched, so the question a sweep can still answer is whether independent
      sampling overtakes sequential revision once it is given strictly more
      draws than the sequential arm gets calls.
    * ``frontier_width`` is bounded above by the initial width, which
      ``experiments.py`` ties to N. With N=3 a frontier of four cannot exist,
      and three means retaining every seed against the default's pruning to
      two.
    """

    seeded_default = default_seeded or SeededRepairProtocol(
        initial_width=3,
        frontier_width=2,
        repairs_per_branch=2,
    )
    settings: list[tuple[str, int, str, SeededRepairProtocol, int | None]] = []
    # The core comparison already supplies the default point, so the
    # sensitivity plans carry only the non-default interventions.
    for repair_slack in (2, 6):
        settings.append(
            (
                "repair_slack",
                repair_slack,
                "atsolver",
                seeded_default,
                None,
            )
        )
    for best_of_n_width in (6, 12):
        settings.append(
            (
                "best_of_n_width",
                best_of_n_width,
                "expert_guided_best_of_n",
                seeded_default,
                best_of_n_width,
            )
        )
    for frontier_width in (seeded_default.initial_width,):
        if frontier_width <= seeded_default.frontier_width:
            continue
        settings.append(
            (
                "frontier_width",
                frontier_width,
                "best_of_n_seeded_atsolver",
                SeededRepairProtocol(
                    initial_width=seeded_default.initial_width,
                    frontier_width=frontier_width,
                    repairs_per_branch=seeded_default.repairs_per_branch,
                ),
                None,
            )
        )
    return settings


def _system_plan(
    *,
    template: FormalCampaignPlan,
    system_id: str,
    spec: dict[str, str],
    implementation_sha256: str,
    protocol_sha256: str,
    seeded: SeededRepairProtocol,
    native_binding: dict,
    best_of_n_width: int | None = None,
    comparison_protocol: str = "core_comparison_v1",
    benchmark_evidence_tier: str,
) -> FormalCampaignPlan:
    resolved_best_of_n_width = best_of_n_width or seeded.initial_width
    sequential = (
        default_sequential_protocol()
        if system_id in {"atsolver", "best_of_n_seeded_atsolver"}
        else None
    )
    panel = _shared_panel(
        template=template,
        implementation_sha256=implementation_sha256,
        seeded=seeded,
        native_binding=native_binding,
        comparison_protocol=comparison_protocol,
        benchmark_evidence_tier=benchmark_evidence_tier,
    )
    panel.update(
        {
            "comparison_system_id": system_id,
            "comparison_system_class": spec["class"],
            "expert_prior_condition": spec["prompt_condition"],
            "expert_prior_enabled": spec["prompt_condition"] == "expert_guided",
            "expert_prior_sha256": (
                EXPERT_PRIOR_SOURCE_SHA256
                if spec["prompt_condition"] == "expert_guided"
                else None
            ),
            "llm_systems_share_expert_prior": (
                spec["prompt_condition"] == "expert_guided"
            ),
            "best_of_n_width": resolved_best_of_n_width,
            "active_agent_arms": {
                "RQ3_M": [spec["rq3_m"]],
                "RQ3_Q": [spec["rq3_q"]],
            },
        }
    )
    return bind_campaign_plan(
        template.model_copy(
            update={
                "plan_id": f"final-core-{system_id}",
                "status": "draft",
                "protocol_sha256": protocol_sha256,
                "workloads": _core_workloads(template, native_binding),
                "rq1_arms": [spec["rq1"]],
                "best_of_n_width": resolved_best_of_n_width,
                "seeded_repair_protocol": seeded,
                "sequential_atsolver_protocol": sequential,
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "core_comparison_v1",
            }
        )
    )


def _master_plan(
    *,
    template: FormalCampaignPlan,
    implementation_sha256: str,
    protocol_sha256: str,
    seeded: SeededRepairProtocol,
    native_binding: dict,
    benchmark_evidence_tier: str,
) -> FormalCampaignPlan:
    panel = _shared_panel(
        template=template,
        implementation_sha256=implementation_sha256,
        seeded=seeded,
        native_binding=native_binding,
        benchmark_evidence_tier=benchmark_evidence_tier,
    )
    panel.update(
        {
            "comparison_system_id": "all_seven_systems",
            "comparison_system_class": "master_comparison",
            "expert_prior_condition": "mixed_by_system",
            "expert_prior_enabled": None,
            "expert_prior_sha256": None,
            "llm_systems_share_expert_prior": False,
            "system_prompt_conditions": {
                system_id: spec["prompt_condition"]
                for system_id, spec in SYSTEMS.items()
            },
            "active_agent_arms": {
                "RQ3_M": list(
                    dict.fromkeys(spec["rq3_m"] for spec in SYSTEMS.values())
                ),
                "RQ3_Q": list(
                    dict.fromkeys(spec["rq3_q"] for spec in SYSTEMS.values())
                ),
            },
        }
    )
    return bind_campaign_plan(
        template.model_copy(
            update={
                "plan_id": "final-core-all-seven-systems",
                "status": "draft",
                "protocol_sha256": protocol_sha256,
                "workloads": _core_workloads(template, native_binding),
                "rq1_arms": list(
                    dict.fromkeys(spec["rq1"] for spec in SYSTEMS.values())
                ),
                "best_of_n_width": seeded.initial_width,
                "seeded_repair_protocol": seeded,
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "core_comparison_v1",
            }
        )
    )


def _rag_query_base_plan(
    *,
    template: FormalCampaignPlan,
    implementation_sha256: str,
    protocol_sha256: str,
    seeded: SeededRepairProtocol,
    native_binding: dict,
    benchmark_evidence_tier: str,
) -> FormalCampaignPlan:
    workloads = []
    for item in template.workloads:
        if "RQ4" not in item.research_questions:
            continue
        bound = bind_workload_plan_to_native_platform(
            item.model_copy(
                update={
                    "research_questions": ["RQ4"],
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                    "q_rebuild_rule": None,
                }
            ),
            environment_fingerprint_sha256=str(
                native_binding["environment_fingerprint_sha256"]
            ),
            backend_versions=dict(native_binding["backend_versions"]),
        )
        workloads.append(bound.model_copy(update={"fixed_action": None}))
    if not workloads:
        raise ValueError("template has no RQ4 query workloads")
    panel = {
        **dict(template.evaluation_panel),
        "comparison_protocol": "rag_query_base_v1",
        "implementation_sha256": implementation_sha256,
        "execution_platform": "autopcg_native_v1",
        "native_driver_binding": native_binding,
        "formal_native_resources_required": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "result_pooling_rule": "native_rag_queries_require_disjoint_native_corpus",
        "benchmark_evidence_tier": benchmark_evidence_tier,
        "claim_eligibility": _claim_eligibility(benchmark_evidence_tier),
    }
    return bind_campaign_plan(
        template.model_copy(
            update={
                "plan_id": "final-native-rag-query-base",
                "status": "draft",
                "protocol_sha256": protocol_sha256,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "seeded_repair_protocol": seeded,
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "evaluation_panel": panel,
                "retiming_repeats": None,
                "retrieval_corpus_path": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "final_native_rag_query_base_v1",
            }
        )
    )


def _rag_corpus_plan(
    *,
    corpus_template: FormalCampaignPlan,
    provider_template: FormalCampaignPlan,
    implementation_sha256: str,
    protocol_sha256: str,
    native_binding: dict,
    benchmark_evidence_tier: str,
) -> FormalCampaignPlan:
    if corpus_template.purpose != "experience_corpus_build":
        raise ValueError("RAG corpus template must be an experience_corpus_build plan")
    if not corpus_template.workloads:
        raise ValueError("RAG corpus template has no workloads")
    source_template_sha256 = corpus_template.evaluation_panel.get(
        "source_corpus_template_plan_sha256"
    ) or corpus_template.plan_sha256
    workloads = [
        bind_workload_plan_to_native_platform(
            item.model_copy(update={"research_questions": ["RQ1"]}),
            environment_fingerprint_sha256=str(
                native_binding["environment_fingerprint_sha256"]
            ),
            backend_versions=dict(native_binding["backend_versions"]),
        )
        for item in corpus_template.workloads
    ]
    panel = {
        **dict(corpus_template.evaluation_panel),
        "comparison_protocol": "native_rag_corpus_build_v1",
        "implementation_sha256": implementation_sha256,
        "execution_platform": "autopcg_native_v1",
        "native_driver_binding": native_binding,
        "formal_native_resources_required": True,
        "incumbent_noise_margin_policy": "disabled_zero",
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "active_agent_arms": {"RQ1": ["structured_free_parent"]},
        "result_pooling_rule": (
            "experience_split_only_selected_verified_incumbents_never_efficacy"
        ),
        "source_corpus_template_plan_sha256": source_template_sha256,
        "benchmark_evidence_tier": "retrieval_corpus_non_efficacy",
        "claim_eligibility": "never_efficacy_training_artifact_only",
    }
    return bind_campaign_plan(
        corpus_template.model_copy(
            update={
                "plan_id": "final-native-rag-corpus-campaign",
                "status": "draft",
                "protocol_sha256": protocol_sha256,
                "provider": provider_template.provider,
                "workloads": workloads,
                "rq1_arms": ["structured_free_parent"],
                "seeds": list(provider_template.seeds),
                "horizon": provider_template.horizon,
                "sequential_atsolver_protocol": default_sequential_protocol(),
                "single_tune_funnel_protocol": None,
                "worker_timeout_sec": provider_template.worker_timeout_sec,
                "failure_penalty_sec": provider_template.failure_penalty_sec,
                "bootstrap_samples": provider_template.bootstrap_samples,
                "analysis_seed": provider_template.analysis_seed,
                "retiming_repeats": None,
                "evaluation_panel": panel,
                "retrieval_corpus_path": None,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": None,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "final_native_rag_corpus_v1",
            }
        )
    )


def _shared_panel(
    *,
    template: FormalCampaignPlan,
    implementation_sha256: str,
    seeded: SeededRepairProtocol,
    native_binding: dict,
    comparison_protocol: str = "core_comparison_v1",
    benchmark_evidence_tier: str,
) -> dict:
    return {
        **dict(template.evaluation_panel),
        "comparison_protocol": comparison_protocol,
        "expert_prior_condition": "expert_guided",
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "implementation_sha256": implementation_sha256,
        "include_seeded_atsolver": True,
        "best_of_n_width": seeded.initial_width,
        "seeded_repair_protocol": seeded.model_dump(mode="json"),
        "fixed_default_uses_llm": False,
        "llm_systems_share_expert_prior": True,
        "no_hidden_rescue": True,
        "result_pooling_rule": "only_identical_implementation_protocol_plan_and_system_ids",
        "execution_platform": "autopcg_native_v1",
        "native_driver_binding": native_binding,
        "formal_native_resources_required": True,
        "benchmark_evidence_tier": benchmark_evidence_tier,
        "claim_eligibility": _claim_eligibility(benchmark_evidence_tier),
        "sensitivity_design": {
            "design": "prespecified_one_factor_at_a_time_separate_plans",
            "repair_slack": [2, template.horizon, 6],
            "best_of_n_width": [seeded.initial_width, 6, 12],
            "frontier_width": [seeded.frontier_width, seeded.initial_width],
            "confirmatory_defaults": {
                "repair_slack": template.horizon,
                "best_of_n_width": seeded.initial_width,
                "frontier_width": seeded.frontier_width,
            },
            "pooling_rule": "never_pool_sensitivity_with_confirmatory",
        },
    }


def _claim_eligibility(benchmark_evidence_tier: str) -> str:
    if benchmark_evidence_tier == "confirmatory_outcome_blind":
        return "eligible_after_approval_freeze_and_complete_postflight"
    if benchmark_evidence_tier == "teacher_screened_primary_population":
        return (
            "eligible_for_prespecified_controller_contrasts_after_linux_reprobe_"
            "approval_freeze_and_complete_postflight"
        )
    if benchmark_evidence_tier == "secondary_posthoc_curated":
        return "secondary_only_never_confirmatory"
    raise ValueError(f"unknown benchmark evidence tier: {benchmark_evidence_tier}")


def _core_workloads(template: FormalCampaignPlan, native_binding: dict):
    allowed = {"RQ1", "RQ3_M", "RQ3_Q"}
    selected = []
    for item in template.workloads:
        questions = [value for value in item.research_questions if value in allowed]
        if questions:
            rq3_present = any(value in {"RQ3_M", "RQ3_Q"} for value in questions)
            bound = bind_workload_plan_to_native_platform(
                item.model_copy(
                    update={
                        "research_questions": questions,
                        "placebo_public_result": None,
                        "placebo_source_provenance_sha256": None,
                    }
                ),
                environment_fingerprint_sha256=str(
                    native_binding["environment_fingerprint_sha256"]
                ),
                backend_versions=dict(native_binding["backend_versions"]),
            )
            selected.append(
                bound
                if rq3_present
                else bound.model_copy(update={"fixed_action": None})
            )
    if not selected:
        raise ValueError("template has no RQ1/RQ3_M/RQ3_Q workloads")
    return selected


def _native_driver_binding(hypre_path: Path, superlu_path: Path) -> dict:
    return build_native_driver_binding(hypre_path, superlu_path)


def _native_driver_binding_from_plan(path: Path) -> dict:
    return native_driver_binding_from_plan(path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regime_counts(workloads) -> dict[str, int]:
    counts = {"S": 0, "M": 0, "Q": 0}
    for item in workloads:
        counts[item.workload.contract.regime] += 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())

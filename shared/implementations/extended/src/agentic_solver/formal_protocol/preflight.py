"""Fail-closed preflight checks for development and claim-bearing campaigns."""

from __future__ import annotations

import json
import os
import platform
import re
from pathlib import Path
from typing import Any, Literal

import agentic_solver

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.formal_protocol.arm_selection import (
    PRIMARY_RQ3_M_ARMS,
    FINAL_NATIVE_PILOT_RQ1_ARMS,
    FINAL_NATIVE_PILOT_RQ3_ARMS,
    plan_requires_live_provider,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3_M_PORTFOLIO_PROBE_PREFIX,
    native_rq3_m_portfolio,
)
from agentic_solver.formal_protocol.campaign_plan import (
    audit_frozen_campaign_plan,
    load_campaign_plan,
    verify_campaign_plan,
)
from agentic_solver.formal_protocol.cost_estimator import estimate_campaign_cost
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    load_frozen_corpus,
)
from agentic_solver.formal_protocol.lifecycle_policy import (
    fixed_action_contract_violation,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_protocol import (
    native_rq2_fixed_parent_action,
)
from agentic_solver.formal_protocol.schemas import DEFAULT_RQ1_ARMS, FormalCampaignPlan
from agentic_solver.formal_protocol.study_constants import (
    PRIMARY_S198_WORKLOAD_IDS_SHA256,
)
from agentic_solver.formal_protocol.workload_summary import (
    build_operator_transition_summary,
)
from agentic_solver.formal_protocol.native_execution import (
    NativeDriverSettings,
    validate_native_driver_binding,
)
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.prompt_binding import resolve_live_prompt_condition
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    advisor_plan_split,
    advisor_population_identity_sha256,
    advisor_population_violations,
    is_advisor_population,
)
from agentic_solver.cli.snapshot_formal_implementation import build_implementation_snapshot

PreflightMode = Literal["pilot", "calibration", "corpus", "formal"]

EXPECTED_RQ1_ARMS = set(DEFAULT_RQ1_ARMS)
# Environment variables each live provider's key may be read from. Presence is
# checked; the value is never read into a check payload, a report, or an
# artifact. Legacy aliases are accepted so an existing exported key still
# satisfies preflight.
_LIVE_KEY_ENV_NAMES: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "minimax": ("MINIMAX_IO_API_KEY", "MINIMAX_API_KEY"),
}


def _live_key_present(provider: str) -> bool:
    return any(os.getenv(name) for name in _LIVE_KEY_ENV_NAMES.get(provider, ()))


PROVIDER_FREE_NATIVE_SMOKE_ACTIVE_ARMS = {
    "RQ3_M": [
        "native_setup_per_rhs",
        "native_full_batch",
        "native_full_batch_verified_rhs_warm_start",
    ],
    "RQ3_Q": [
        "cold_static",
        "warm_start",
        "cross_matrix_setup_reuse",
        "setup_reuse_krylov_recycling",
    ],
}
SECRET_PATTERNS = (
    re.compile(r"sk-cp-[A-Za-z0-9_-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
)


def _expected_population_split(
    *,
    mode: PreflightMode,
    comparison_protocol: str | None,
) -> str:
    if comparison_protocol == "rq2_feedback_source_v1":
        return "development_feedback_source"
    return {
        "pilot": "development",
        "calibration": "development",
        "corpus": "experience_corpus",
        "formal": "formal_evaluation",
    }[mode]


def audit_campaign_preflight(
    *,
    repo_root: Path,
    plan_path: Path,
    population_path: Path,
    mode: PreflightMode,
    require_live_key: bool = True,
) -> dict[str, Any]:
    """Return a reproducible preflight report without making provider calls."""
    root = repo_root.resolve()
    plan_file = plan_path.resolve()
    population_file = population_path.resolve()
    checks: list[dict[str, Any]] = []

    try:
        plan = load_campaign_plan(plan_file, require_frozen=False)
    except (OSError, ValueError) as exc:
        return _report(mode, plan_file, [_check("plan_load", False, str(exc))], None)

    expected_import = (root / "src" / "agentic_solver" / "__init__.py").resolve()
    observed_import = Path(agentic_solver.__file__).resolve()
    _append(
        checks,
        "local_import_origin",
        observed_import == expected_import,
        f"expected={expected_import}, observed={observed_import}",
    )
    _append(checks, "plan_hash", verify_campaign_plan(plan), "campaign plan hash is valid")
    runtime_snapshot = build_implementation_snapshot(
        repo_root=root,
        label="preflight-runtime-verification",
    )
    _append(
        checks,
        "implementation_snapshot_binding",
        runtime_snapshot["snapshot_sha256"] == plan.protocol_sha256,
        (
            f"plan={plan.protocol_sha256}, "
            f"current_repo={runtime_snapshot['snapshot_sha256']}"
        ),
    )
    expected_purpose = {
        "pilot": "development_pilot",
        "calibration": "development_pilot",
        "corpus": "experience_corpus_build",
        "formal": "formal_evaluation",
    }[mode]
    _append(
        checks,
        "plan_purpose",
        plan.purpose == expected_purpose,
        f"expected {expected_purpose}, observed {plan.purpose}",
    )
    if mode in {"calibration", "corpus", "formal"}:
        frozen_blockers = audit_frozen_campaign_plan(plan, plan_path=plan_file)
        _append(
            checks,
            "frozen_plan_and_bindings",
            not frozen_blockers,
            "; ".join(frozen_blockers) if frozen_blockers else "all hashes and bound artifacts verified",
        )
    else:
        _append(
            checks,
            "development_status",
            plan.status == "draft",
            "pilot must remain draft/development evidence and cannot be relabelled formal",
        )

    binding_validation = bool(plan.evaluation_panel.get("contract_binding_validation"))
    rq1_present = any("RQ1" in item.research_questions for item in plan.workloads)
    numerical_calibration = (
        mode == "pilot"
        and plan.evaluation_panel.get("pilot_role") == "numerical_contract_calibration"
    )
    provider_free_native_smoke = (
        mode == "pilot"
        and plan.evaluation_panel.get("pilot_role")
        == "provider_free_native_mechanics"
    )
    rq4_present = any("RQ4" in item.research_questions for item in plan.workloads)
    comparison_protocol = plan.evaluation_panel.get("comparison_protocol")
    final_native_pilot = (
        mode == "pilot"
        and comparison_protocol == "native_four_workload_development_pilot_v1"
        and not provider_free_native_smoke
    )
    current_core_comparison = comparison_protocol in {
        "core_comparison_v1",
        "matched_call_ablation_v1",
    }
    legacy_core_comparison = comparison_protocol in {
        "teacher_core_three_baselines_two_methods_v1",
        "teacher_core_matched_total_calls_ablation_v1",
    }
    sensitivity_comparison = comparison_protocol == "native_sensitivity_ofat_v1"
    rq1_matched_feedback = comparison_protocol in {
        "rq1_matched_feedback_v1",
        "rq1_matched_feedback_v2",
        "rq1_matched_feedback_v3",
    }
    rq1_matched_feedback_current = comparison_protocol in {
        "rq1_matched_feedback_v2",
        "rq1_matched_feedback_v3",
    }
    rq1_budget_sensitivity = comparison_protocol == "rq1_budget_sensitivity_v1"
    rq2_fixed_parent = comparison_protocol == "rq2_fixed_parent_feedback_v1"
    rq2_feedback_source = comparison_protocol == "rq2_feedback_source_v1"
    rq3_m_primary = comparison_protocol == "rq3_m_native_amortization_v4"
    rq3_m_calibration = (
        comparison_protocol == "rq3_m_development_portfolio_probe_v1"
    )
    rq3_q_primary = comparison_protocol in {
        "rq3_q_native_lifecycle_v3",
        "rq3_q_policy_transition_v2",
    }
    c2_multimodal = comparison_protocol in {
        "c2_multimodal_channels_v1",
        "c2_multimodal_channels_v2",
    }
    c3_resource = comparison_protocol in {
        "c3_memory_sweep_v2",
        "c3_tolerance_sweep_v2",
        "c3_fill_sweep_v2",
    }
    c4_retrieval = comparison_protocol == "c4_retrieval_channels_v1"
    final_core_comparison = current_core_comparison or legacy_core_comparison
    single_system_comparison = (
        final_core_comparison
        or sensitivity_comparison
        or rq1_matched_feedback
        or rq1_budget_sensitivity
    )
    corpus_build = plan.purpose == "experience_corpus_build"
    final_core_rq1_arms = {
        "package_default",
        "one_shot",
        "independent_best_of_n",
        "structured_free_parent",
        "best_of_n_seeded_atsolver",
    }
    expected_rq1_arms = (
        {"channel_C", "channel_D", "channel_E", "channel_G"}
        if c2_multimodal
        else {"scripted_ilu_k"}
        if comparison_protocol == "c3_fill_sweep_v2"
        else {"fixed_expert", "single_call", "full"}
        if c3_resource
        else {
            "no_rag",
            "knowledge",
            "knowledge_experience",
            "static_text",
            "knowledge_static_experience_control",
        }
        if c4_retrieval
        else
        {"package_default"}
        if provider_free_native_smoke
        else {"package_default", "expert_rules", "random_legal_search", "fixed_gmres_no_pc"}
        if numerical_calibration
        else {
            "package_default",
            "one_shot",
            "fixed_gmres_no_pc",
            "expert_rules",
            "random_legal_search",
        }
        if binding_validation
        else {"structured_free_parent"}
        if corpus_build
        else {"structured_free_parent"}
        if rq2_feedback_source
        else set(FINAL_NATIVE_PILOT_RQ1_ARMS)
        if final_native_pilot
        else {
            "one_shot",
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_sequential",
            "structured_free_parent",
        }
        if rq1_matched_feedback_current
        else {"independent_best_of_n", "structured_free_parent"}
        if rq1_matched_feedback or rq1_budget_sensitivity
        else final_core_rq1_arms
        if single_system_comparison
        else EXPECTED_RQ1_ARMS
    )
    rq1_ok = not rq1_present or bool(plan.rq1_arms) and (
        set(plan.rq1_arms) <= expected_rq1_arms
        if single_system_comparison
        else set(plan.rq1_arms) == expected_rq1_arms
    )
    _append(
        checks,
        "rq1_arm_design",
        rq1_ok,
        (
            "numerical calibration uses distinct deterministic/seeded probes; binding validation "
            "uses mandatory anchors; corpus builds use only the structured source policy; "
            "live pilots require the complete matched search design"
        ),
    )
    if final_native_pilot:
        active = plan.evaluation_panel.get("active_agent_arms")
        final_native_active_ok = isinstance(active, dict) and all(
            set(active.get(question) or []) == set(FINAL_NATIVE_PILOT_RQ3_ARMS)
            for question in ("RQ3_M", "RQ3_Q")
        )
        _append(
            checks,
            "native_pilot_active_arms",
            final_native_active_ok,
            "native live pilot must use only the final native M/Q systems",
        )
    if rq3_m_primary:
        rq3_description = (
            "RQ3-M primary requires the seven prespecified systems, the "
            "complete 35-operator advisor population crossed with K={2,8,32}, and matched 3/3 "
            "budgets for the frozen expert, ranker, model search, and ATSolver"
            if plan.evaluation_panel.get("population_id") == "advisor-research-v1"
            else
            "RQ3-M primary requires the seven prespecified systems, the full "
            "K={2,4,8,16,32} grid, and matched 4/4 budgets for the frozen expert, "
            "ranker, model search, and ATSolver"
        )
        _append(
            checks,
            "rq3_m_primary_design",
            _rq3_m_primary_protocol_valid(plan),
            rq3_description,
        )
    if rq2_fixed_parent:
        rq2_description = (
            "RQ2 requires all 35 advisor research workloads as outcome-blind "
            "candidate parents with exact 3/3 budgets, one shared native parent "
            "per workload, and the prespecified conditional child estimand"
            if plan.evaluation_panel.get("population_id") == "advisor-research-v1"
            else
            "RQ2 requires the complete provenance-distinct 198-workload S B=4 "
            "candidate-parent panel, one shared native parent per workload, and "
            "the prespecified conditional child estimand"
        )
        _append(
            checks,
            "rq2_fixed_parent_design",
            _rq2_fixed_parent_protocol_valid(plan),
            rq2_description,
        )
    if rq3_m_calibration:
        _append(
            checks,
            "rq3_m_control_calibration_design",
            _rq3_m_control_calibration_valid(plan),
            (
                "RQ3-M calibration must be development-only, provider-free, portfolio-complete, "
                "and crossed with the prespecified RHS-count grid"
            ),
        )
    if rq3_q_primary:
        _append(
            checks,
            "rq3_q_workload_arm_eligibility",
            _rq3_q_primary_protocol_valid(plan),
            (
                "RQ3-Q evidence must use the prespecified operator-transition stratum "
                "compatible with its active lifecycle arms"
            ),
        )
    if c2_multimodal or c3_resource or c4_retrieval:
        contribution_violations = _contribution_protocol_violations(plan)
        _append(
            checks,
            "four_contribution_design",
            not contribution_violations,
            "; ".join(contribution_violations)
            if contribution_violations
            else "contribution arm, invariant, and workload-cross contracts verified",
        )
    if single_system_comparison:
        _append(
            checks,
            "core_search_protocol",
            (
                _sensitivity_protocol_valid(plan)
                if sensitivity_comparison
                else _rq1_matched_feedback_valid(plan)
                if rq1_matched_feedback or rq1_budget_sensitivity
                else (
                    plan.best_of_n_width == plan.seeded_repair_protocol.initial_width
                    if comparison_protocol
                    in {"core_comparison_v1", "teacher_core_three_baselines_two_methods_v1"}
                    else plan.best_of_n_width
                    == plan.seeded_repair_protocol.proposals_per_unit
                )
            )
            and _core_prompt_protocol_valid(
                plan,
                current_protocol=(
                    current_core_comparison
                    or sensitivity_comparison
                    or rq1_matched_feedback
                    or rq1_budget_sensitivity
                ),
            )
            and plan.evaluation_panel.get("no_hidden_rescue") is True,
            (
                "Best-of-N and seeded roots must share N; direct and expert-guided prompt "
                "conditions must be explicit; parser retry, fallback, and baseline-answer "
                "rescue remain forbidden"
            ),
        )
        if not (rq1_matched_feedback or rq1_budget_sensitivity):
            _append(
                checks,
                "core_active_arm_mapping",
                _core_active_arm_mapping_valid(plan),
                "S/M/Q active arms must map to the same declared comparison system",
            )
    if any(
        item.workload.contract.execution_platform == "autopcg_native_v1"
        for item in plan.workloads
    ):
        native_violations = _native_plan_violations(
            plan=plan,
            repo_root=root,
            mode=mode,
        )
        _append(
            checks,
            "native_execution_platform_binding",
            not native_violations,
            "; ".join(native_violations)
            if native_violations
            else "native contracts, actions, receipts, and resource mode are consistent",
        )
    if numerical_calibration:
        _append(
            checks,
            "numerical_calibration_provider",
            plan.provider.provider == "scripted",
            "numerical calibration must not be presented as live-provider efficacy",
        )
    if provider_free_native_smoke:
        _append(
            checks,
            "provider_free_native_smoke_design",
            plan.provider.provider == "scripted"
            and plan.rq1_arms == ["package_default"]
            and plan.evaluation_panel.get("active_agent_arms")
            == PROVIDER_FREE_NATIVE_SMOKE_ACTIVE_ARMS,
            "provider-free smoke must execute only native typed controls",
        )
    _append(
        checks,
        "statistical_parameters_bound",
        plan.failure_penalty_sec > 0
        and plan.bootstrap_samples >= 1000,
        (
            f"penalty={plan.failure_penalty_sec}, bootstrap={plan.bootstrap_samples}, "
            f"analysis_seed={plan.analysis_seed}"
        ),
    )
    _append(
        checks,
        "deterministic_provider_settings",
        _provider_settings_valid(plan),
        (
            "scripted temperature must be zero; GPT-5.6 Terra sampling controls must "
            "be omitted with a frozen reasoning effort; MiniMax legacy plans retain "
            "their documented bounds; unsupported request seeds must not be claimed"
        ),
    )
    if plan_requires_live_provider(plan):
        try:
            resolved_prompt_condition = resolve_live_prompt_condition(
                plan.evaluation_panel
            )
        except ValueError as exc:
            prompt_condition_valid = False
            prompt_condition_description = str(exc)
        else:
            prompt_condition_valid = True
            prompt_condition_description = (
                f"live proposer prompt condition resolves to "
                f"{resolved_prompt_condition}"
            )
        _append(
            checks,
            "live_proposer_prompt_condition",
            prompt_condition_valid,
            prompt_condition_description,
        )
    if mode in {"calibration", "corpus", "formal"}:
        _append(
            checks,
            "provider_pricing_frozen",
            plan.provider.input_price_per_million_usd is not None
            and plan.provider.output_price_per_million_usd is not None
            and (
                plan.provider.transport != "anthropic_messages"
                or (
                    plan.provider.cache_read_price_per_million_usd is not None
                    and plan.provider.cache_creation_price_per_million_usd is not None
                )
            )
            and bool(plan.provider.pricing_source),
            "formal token-cost conversion requires standard and transport-specific cache rates",
        )

    key_present = _live_key_present(plan.provider.provider)
    _append(
        checks,
        "live_key_present",
        key_present
        or not require_live_key
        or plan.provider.provider not in _LIVE_KEY_ENV_NAMES
        or not plan_requires_live_provider(plan),
        f"{plan.provider.provider} key presence is checked without reading it into any artifact",
    )
    _append(
        checks,
        "repository_secret_scan",
        not _secret_paths(root),
        "no MiniMax or Google API credential pattern may appear in repository text files",
    )

    try:
        population = json.loads(population_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _append(checks, "population_load", False, str(exc))
    else:
        advisor_population = is_advisor_population(population)
        allowed_population_statuses = (
            {"frozen"}
            if mode in {"calibration", "corpus", "formal"}
            else {"candidate", "pass", "ready_for_review", "frozen"}
        )
        if advisor_population:
            try:
                population_identity_sha256 = advisor_population_identity_sha256(
                    population
                )
            except ValueError as exc:
                population_identity_sha256 = ""
                population_identity_violation = str(exc)
            else:
                population_identity_violation = ""
            population_violations = advisor_population_violations(
                population,
                allowed_statuses=allowed_population_statuses,
            )
        else:
            try:
                population_identity_sha256 = formal_population_identity_sha256(
                    population
                )
            except ValueError as exc:
                population_identity_sha256 = ""
                population_identity_violation = str(exc)
            else:
                population_identity_violation = ""
            population_violations = formal_population_violations(
                population,
                allowed_statuses=allowed_population_statuses,
            )
        _append(
            checks,
            "population_schema",
            not population_violations and not population_identity_violation,
            (
                "; ".join([*population_violations[:20], population_identity_violation]).strip("; ")
                if population_violations or population_identity_violation
                else "publication population schema and fingerprints verified"
            ),
        )
        if advisor_population:
            known_split = {
                advisor_family_sha256(row): advisor_plan_split(
                    row, purpose=plan.purpose
                )
                for row in population.get("rows", [])
            }
        else:
            known_split = {
                str(row["benchmark_spec_sha256"]): str(row["split"])
                for row in population.get("rows", [])
                if row.get("benchmark_spec_sha256") and row.get("split")
            }
        used = {
            value
            for item in plan.workloads
            for value in item.workload.provenance_sha256s
        }
        missing = sorted(used - set(known_split))
        expected_split = _expected_population_split(
            mode=mode,
            comparison_protocol=comparison_protocol,
        )
        if advisor_population and rq2_feedback_source:
            expected_split = "development"
        wrong_split = sorted(
            value
            for value in used
            if known_split.get(value) != expected_split
        )
        _append(
            checks,
            "population_provenance",
            not missing and not wrong_split,
            f"missing={len(missing)}, wrong_split={len(wrong_split)}",
        )
        if (
            advisor_population
            and comparison_protocol == "c2_multimodal_channels_v2"
        ):
            expected_workload_ids = sorted(
                str(row["workload_id"]) for row in population.get("rows", [])
            )
            observed_workload_ids = sorted(
                str(item.workload.workload_id) for item in plan.workloads
            )
            expected_candidate_sha256 = str(
                population.get("candidate_sha256")
                or population.get("source_candidate_sha256")
                or ""
            )
            _append(
                checks,
                "c2_exact_research_population",
                observed_workload_ids == expected_workload_ids
                and plan.evaluation_panel.get("population_candidate_sha256")
                == expected_candidate_sha256
                and plan.evaluation_panel.get(
                    "prespecified_panel_identity_sha256"
                )
                == canonical_sha256(expected_workload_ids),
                (
                    f"expected={len(expected_workload_ids)}, "
                    f"observed={len(observed_workload_ids)}"
                ),
            )
        if rq4_present and not advisor_population:
            known_blocks = {
                str(row["benchmark_spec_sha256"]): str(row.get("split_group") or "")
                for row in population.get("rows", [])
                if row.get("benchmark_spec_sha256")
            }
            rq4_used = {
                value
                for item in plan.workloads
                if "RQ4" in item.research_questions
                for value in item.workload.provenance_sha256s
            }
            declared_block_map = {
                str(key): str(value)
                for key, value in dict(
                    plan.evaluation_panel.get("rq4_provenance_block_map") or {}
                ).items()
            }
            expected_block_map = {
                value: known_blocks.get(value, "") for value in rq4_used
            }
            _append(
                checks,
                "rq4_query_provenance_blocks",
                bool(rq4_used)
                and declared_block_map == expected_block_map
                and all(expected_block_map.values()),
                (
                    f"rq4_queries={len(rq4_used)}, "
                    f"declared_blocks={len(declared_block_map)}"
                ),
            )
            rag_protocol = dict(plan.evaluation_panel.get("rag_protocol") or {})
            expected_rag_protocol = {
                "card_schema_version": "atsolver.experience-card.v2",
                "corpus_schema_version": "atsolver.frozen-experience-corpus.v2",
                "promotion_policy_version": (
                    "selected-incumbent-positive-only-same-policy-v1"
                ),
                "compatibility_policy_version": "public-contract-filter-v1",
                "ranking_policy_version": "deterministic-public-feature-rank-v1",
                "serialization_policy_version": "canonical-json-utf8-byte-match-v1",
                "primary_contrast": "rq4_off_vs_rq4_compatible",
                "online_updates_allowed": False,
                "matched_card_count": plan.retrieval_limit,
            }
            _append(
                checks,
                "rq4_protocol_declaration",
                rag_protocol == expected_rag_protocol,
                "frozen RAG schema/filter/rank/context policies must be explicit",
            )
            corpus_path = Path(str(plan.retrieval_corpus_path or ""))
            if not corpus_path.is_absolute():
                corpus_path = plan_file.parent / corpus_path
            try:
                corpus = load_frozen_corpus(corpus_path)
            except (OSError, ValueError) as exc:
                _append(checks, "rq4_corpus_content_audit", False, str(exc))
            else:
                all_evaluation_hashes = {
                    str(row["benchmark_spec_sha256"])
                    for row in population.get("rows", [])
                    if row.get("split") == "formal_evaluation"
                    and row.get("benchmark_spec_sha256")
                }
                all_evaluation_blocks = {
                    str(row["split_group"])
                    for row in population.get("rows", [])
                    if row.get("split") == "formal_evaluation" and row.get("split_group")
                }
                corpus_violations = audit_corpus_provenance(
                    corpus,
                    evaluation_provenance_sha256s=all_evaluation_hashes,
                    evaluation_provenance_block_sha256s=all_evaluation_blocks,
                )
                _append(
                    checks,
                    "rq4_corpus_content_audit",
                    not corpus_violations
                    and corpus.source_population_sha256
                    == population_identity_sha256
                    and corpus.source_protocol_sha256 == plan.protocol_sha256,
                    (
                        "; ".join(corpus_violations)
                        if corpus_violations
                        else (
                            "corpus schema, evidence, source implementation, and full "
                            "evaluation split isolation verified"
                        )
                    ),
                )
        if c4_retrieval:
            c4_violations = _c4_bound_artifact_violations(
                plan=plan,
                plan_path=plan_file,
            )
            _append(
                checks,
                "c4_bound_context_artifacts",
                not c4_violations,
                "; ".join(c4_violations)
                if c4_violations
                else "knowledge, static control, and family-disjoint frozen experience are bound",
            )
        if mode == "pilot" and not binding_validation:
            scale = _pilot_scale_coverage(population.get("rows", []), used)
            _append(
                checks,
                "pilot_scale_coverage",
                bool(scale["dimension_covered"] and scale["nnz_covered"]),
                (
                    f"pilot max n/nnz={scale['pilot_max_n']}/{scale['pilot_max_nnz']}; "
                    f"evaluation max n/nnz={scale['evaluation_max_n']}/{scale['evaluation_max_nnz']}"
                ),
            )

    regimes = {item.workload.contract.regime for item in plan.workloads}
    if mode == "pilot" and not binding_validation:
        _append(
            checks,
            "pilot_regime_coverage",
            regimes == {"S", "M", "Q"},
            f"observed regimes={sorted(regimes)}",
        )
    if mode == "pilot" and binding_validation:
        observed_conditions = {
            (
                int(item.workload.contract.peak_memory_bytes or 0),
                float(item.workload.contract.per_action_timeout_sec or 0.0),
            )
            for item in plan.workloads
        }
        _append(
            checks,
            "binding_validation_design",
            plan.provider.provider == "scripted"
            and len(observed_conditions) == 3
            and bool(plan.evaluation_panel.get("calibration_candidate_sha256")),
            (
                "resource binding replay must be provider-free, hash-bound to calibration, "
                "and contain exactly relaxed/RAM-strict/time-strict conditions"
            ),
        )
    _append(
        checks,
        "timeout_ordering",
        _timeouts_valid(plan),
        "provider timeout and action timeout must fit inside each workload deadline; worker timeout must exceed it",
    )

    estimate = estimate_campaign_cost(plan)
    if mode in {"calibration", "corpus", "formal"}:
        _append(
            checks,
            "claim_campaign_cost_estimate_complete",
            bool(estimate["final_budget_eligible"]),
            (
                "main claim-bearing evaluation must bind either an embedded contract grid or "
                "separate prespecified non-pooled sensitivity plans; a separately "
                "prespecified non-pooled appendix may use its frozen stress contract; a frozen "
                "corpus campaign requires its canonical calibrated contract"
            ),
        )
    return _report(mode, plan_file, checks, estimate)


def _provider_settings_valid(plan: FormalCampaignPlan) -> bool:
    if plan.provider.request_seed_supported:
        return False
    if plan.provider.provider == "scripted":
        return plan.provider.temperature == 0.0
    if plan.provider.provider == "gemini":
        return (
            plan.provider.model_id == "gemini-3.8-flash"
            and plan.provider.transport == "gemini_generate_content"
            and plan.provider.temperature is None
            and plan.provider.thinking_level in {"low", "medium", "high"}
            and plan.provider.max_completion_tokens <= 65_536
        )
    if plan.provider.provider == "anthropic":
        return (
            plan.provider.transport == "anthropic_messages"
            and plan.provider.temperature is None
            and plan.provider.effort is not None
            and plan.provider.input_price_per_million_usd is not None
            and plan.provider.max_completion_tokens <= 65_536
        )
    if plan.provider.provider == "openai":
        return (
            plan.provider.transport == "openai_chat"
            and plan.provider.temperature is None
            and plan.provider.effort is not None
            and plan.provider.input_price_per_million_usd is not None
            and plan.provider.max_completion_tokens <= 65_536
        )
    documented_models = {
        "MiniMax-M2.7",
        "MiniMax-M2.7-highspeed",
        "MiniMax-M2.5",
        "MiniMax-M2.5-highspeed",
        "MiniMax-M2.1",
        "MiniMax-M2.1-highspeed",
        "MiniMax-M2",
    }
    transport = getattr(plan.provider, "transport", "openai_chat")
    output_limit = {
        "openai_chat": 2048,
        "anthropic_messages": 204800,
    }.get(transport)
    return (
        output_limit is not None
        and
        plan.provider.model_id in documented_models
        and 0.0 < plan.provider.temperature <= 1.0
        and getattr(plan.provider, "max_completion_tokens", 1800) <= output_limit
    )


def _contribution_protocol_violations(plan: FormalCampaignPlan) -> list[str]:
    """Validate the executable differences that identify C2, C3, and C4."""

    panel = plan.evaluation_panel
    protocol = panel.get("comparison_protocol")
    violations: list[str] = []
    if (
        plan.provider.provider != "openai"
        or plan.provider.model_id != "gpt-5.6-terra"
        or plan.provider.transport != "openai_chat"
        or plan.provider.temperature is not None
        or plan.provider.effort != "medium"
    ):
        violations.append("contribution_provider_not_frozen_openai_gpt_5_6_terra")
    if not all(item.research_questions == ["RQ1"] for item in plan.workloads):
        violations.append("contribution_workloads_not_rq1_runtime_units")
    if protocol in {"c2_multimodal_channels_v1", "c2_multimodal_channels_v2"}:
        channels = dict(panel.get("channels") or {})
        expected_arms = ["channel_C", "channel_D", "channel_E", "channel_G"]
        if plan.rq1_arms != expected_arms:
            violations.append("c2_arm_order_or_membership_mismatch")
        if plan.horizon != 1 or plan.best_of_n_width != 1:
            violations.append("c2_must_be_one_shot")
        expected_count = 7 if protocol.endswith("_v1") else 35
        if len(plan.workloads) != expected_count:
            violations.append("c2_population_workload_count_mismatch")
        if protocol.endswith("_v2"):
            if panel.get("population_scope") != "all_35_advisor_research_workloads":
                violations.append("c2_population_scope_mismatch")
            if panel.get("population_workload_count") != 35:
                violations.append("c2_population_declaration_mismatch")
            if panel.get("prespecified_panel_identity_sha256") != _workload_id_set_sha256(plan):
                violations.append("c2_population_identity_mismatch")
        if set(channels) != {"C", "D", "E", "G"} or channels.get("C") != []:
            violations.append("c2_channel_declaration_invalid")
        elif set(channels.get("D") or []) | set(channels.get("E") or []) != set(
            channels.get("G") or []
        ) or set(channels.get("D") or []) & set(channels.get("E") or []):
            violations.append("c2_channel_partition_invalid")
        if "only pixels vary" not in str(panel.get("design_invariant") or ""):
            violations.append("c2_pixel_only_invariant_missing")
        if panel.get("panel_identification_protocol") != (
            "shared_four_text_slots_then_selected_png_v1"
        ):
            violations.append("c2_panel_identification_protocol_mismatch")
    elif protocol in {
        "c3_memory_sweep_v2",
        "c3_tolerance_sweep_v2",
        "c3_fill_sweep_v2",
    }:
        axis = str(panel.get("sweep_axis") or "")
        expected_axis = protocol.removeprefix("c3_").removesuffix("_sweep_v2")
        if axis != expected_axis:
            violations.append("c3_sweep_axis_mismatch")
        expected_arms = (
            ["scripted_ilu_k"]
            if axis == "fill"
            else ["fixed_expert", "single_call", "full"]
        )
        if plan.rq1_arms != expected_arms:
            violations.append("c3_arm_order_or_membership_mismatch")
        expected_values = {
            "memory": [192, 512, 4096],
            "tolerance": [1e-6, 1e-8, 1e-10],
            "fill": [0, 1, 2, 4],
        }.get(axis)
        if panel.get("sweep_values") != expected_values:
            violations.append("c3_sweep_values_mismatch")
        expected_count = {"memory": 105, "tolerance": 105, "fill": 420}.get(axis)
        if len(plan.workloads) != expected_count:
            violations.append("c3_workload_cross_incomplete")
        if panel.get("population_scope") != "all_35_advisor_research_workloads":
            violations.append("c3_population_scope_mismatch")
        if panel.get("population_workload_count") != 35:
            violations.append("c3_population_declaration_mismatch")
        base_ids = {
            item.workload.workload_id.split("::", 1)[0]
            for item in plan.workloads
        }
        if (
            len(base_ids) != 35
            or panel.get("prespecified_panel_identity_sha256")
            != canonical_sha256(sorted(base_ids))
        ):
            violations.append("c3_population_identity_mismatch")
        if panel.get("enforcement") != "linux_cgroup_v2_kernel_enforced_peak_rss":
            violations.append("c3_kernel_memory_enforcement_missing")
        if panel.get("reprobe_required_before_claim") is not True:
            violations.append("c3_linux_reprobe_requirement_missing")
        probe = panel.get("probe")
        expected_caps = {"192", "512", "4096"}
        if not isinstance(probe, dict) or len(probe) != 35 or any(
            not isinstance(record, dict)
            or set(dict(record.get("routes") or {})) != expected_caps
            for record in probe.values()
        ):
            violations.append("c3_formal_host_route_map_not_bound")
        if panel.get("execution_readiness") != (
            "runnable_after_c3_formal_host_reprobe_binding"
        ):
            violations.append("c3_execution_readiness_still_blocked")
        for field in (
            "formal_host_reprobe_artifact_sha256",
            "formal_host_reprobe_campaign_set_sha256",
        ):
            value = panel.get(field)
            if not isinstance(value, str) or len(value) != 64:
                violations.append(f"c3_{field}_missing")
        if axis == "fill":
            for item in plan.workloads:
                if item.fixed_action is None:
                    violations.append("c3_fill_action_not_frozen")
                    break
                configuration = item.fixed_action.action.configuration
                try:
                    normalized = normalize_configuration(
                        configuration,
                        trusted_spd=False,
                    )
                except ValueError:
                    violations.append("c3_fill_action_configuration_invalid")
                    break
                if configuration != normalized:
                    violations.append("c3_fill_action_configuration_not_canonical")
                    break
    elif protocol == "c4_retrieval_channels_v1":
        if plan.rq1_arms != [
            "no_rag",
            "knowledge",
            "knowledge_experience",
            "static_text",
            "knowledge_static_experience_control",
        ]:
            violations.append("c4_arm_order_or_membership_mismatch")
        if len(plan.workloads) != 35:
            violations.append("c4_population_count_mismatch")
        if panel.get("knowledge_retrieval_limit") != 3:
            violations.append("c4_knowledge_limit_mismatch")
        if panel.get("experience_retrieval_limit") != 2 or plan.retrieval_limit != 2:
            violations.append("c4_experience_limit_mismatch")
        if panel.get("static_text_target_bytes") != 4096:
            violations.append("c4_static_byte_target_mismatch")
        if panel.get("expert_prior_enabled") is not True or panel.get(
            "expert_prior_sha256"
        ) != EXPERT_PRIOR_SOURCE_SHA256:
            violations.append("c4_shared_expert_prior_missing")
        bank = dict(panel.get("experience_bank") or {})
        if bank.get("exclusion_granularity") != "family_id":
            violations.append("c4_family_exclusion_not_declared")
    else:
        violations.append("unknown_contribution_protocol")
    return sorted(set(violations))


def _c4_bound_artifact_violations(
    *, plan: FormalCampaignPlan, plan_path: Path
) -> list[str]:
    violations: list[str] = []
    panel = plan.evaluation_panel
    root = Path(__file__).resolve().parents[3]

    def resolve(value: str) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        rooted = root / candidate
        return rooted if rooted.is_file() else plan_path.parent / candidate

    knowledge_meta = dict(panel.get("knowledge_base") or {})
    for label, raw_path in (
        ("knowledge", str(knowledge_meta.get("path") or "")),
        ("static", str(panel.get("static_text_path") or "")),
    ):
        path = resolve(raw_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            violations.append(f"c4_{label}_artifact_unreadable")
            continue
        if label == "knowledge" and (
            payload.get("version") != "student-knowledge-v1"
            or len(payload.get("knowledge") or []) != 16
        ):
            violations.append("c4_knowledge_artifact_invalid")
        if label == "knowledge" and panel.get(
            "knowledge_base_sha256"
        ) != canonical_sha256(payload):
            violations.append("c4_knowledge_artifact_hash_mismatch")
        if label == "static" and (
            payload.get("schema_version") != "atsolver-c4-static-control-v1"
            or len(payload.get("cards") or []) != 3
        ):
            violations.append("c4_static_artifact_invalid")
        if label == "static" and panel.get(
            "static_text_sha256"
        ) != canonical_sha256(payload):
            violations.append("c4_static_artifact_hash_mismatch")
    if not plan.retrieval_corpus_path:
        violations.append("c4_experience_corpus_not_bound")
        return sorted(set(violations))
    corpus_path = resolve(plan.retrieval_corpus_path)
    try:
        corpus = load_frozen_corpus(corpus_path)
    except (OSError, ValueError):
        violations.append("c4_experience_corpus_invalid")
        return sorted(set(violations))
    evaluation_families = {
        value
        for item in plan.workloads
        for value in item.workload.provenance_sha256s
    }
    violations.extend(
        f"c4_{value}"
        for value in audit_corpus_provenance(
            corpus,
            evaluation_provenance_sha256s=evaluation_families,
            evaluation_provenance_block_sha256s=evaluation_families,
        )
    )
    if corpus.source_protocol_sha256 != plan.protocol_sha256:
        violations.append("c4_corpus_protocol_hash_mismatch")
    if panel.get("execution_readiness") not in {
        "runnable_after_core_artifact_sealing",
        "runnable_after_experience_bank_binding",
    }:
        violations.append("c4_execution_readiness_still_blocked")
    return sorted(set(violations))


def _core_active_arm_mapping_valid(plan: FormalCampaignPlan) -> bool:
    mapping = plan.evaluation_panel.get("active_agent_arms")
    if not isinstance(mapping, dict):
        return False
    mapping_by_s = {
        "package_default": ("package_default", "package_default"),
        "one_shot": ("joint_one_shot", "joint_one_shot"),
        "independent_best_of_n": (
            "joint_independent_best_of_n",
            "joint_independent_best_of_n",
        ),
        "structured_free_parent": ("joint_structured", "joint_structured"),
        "best_of_n_seeded_atsolver": (
            "joint_seeded_atsolver",
            "joint_seeded_atsolver",
        ),
    }
    if not plan.rq1_arms or any(arm not in mapping_by_s for arm in plan.rq1_arms):
        return False
    expected_m = [mapping_by_s[arm][0] for arm in plan.rq1_arms]
    expected_q = [mapping_by_s[arm][1] for arm in plan.rq1_arms]
    return mapping.get("RQ3_M") == expected_m and mapping.get("RQ3_Q") == expected_q


def _core_prompt_protocol_valid(
    plan: FormalCampaignPlan, *, current_protocol: bool
) -> bool:
    panel = plan.evaluation_panel
    condition = (
        panel.get("expert_prior_condition")
        if current_protocol
        else panel.get("teacher_baseline_prompt_condition")
    )
    active_hash = (
        panel.get("expert_prior_sha256")
        if current_protocol
        else panel.get("teacher_expert_prior_source_sha256")
    )
    enabled = panel.get("expert_prior_enabled")
    system_id = panel.get("comparison_system_id")
    if system_id == "fixed_default":
        return (
            condition == "not_applicable"
            and enabled is False
            and active_hash is None
            and panel.get("fixed_default_uses_llm") is False
        )
    if system_id in {"direct_one_shot", "direct_best_of_n"}:
        return condition == "direct" and enabled is False and active_hash is None
    if system_id in {
        "expert_guided_one_shot",
        "expert_guided_best_of_n",
        "atsolver",
        "best_of_n_seeded_atsolver",
        "independent_best_of_total_calls_ablation",
        "rq1_matched_feedback",
    }:
        return (
            condition == "expert_guided"
            and enabled is True
            and active_hash == EXPERT_PRIOR_SOURCE_SHA256
        )
    if (
        panel.get("comparison_protocol") == "rq1_budget_sensitivity_v1"
        and system_id
        in {
            "rq1_budget_sensitivity_b2",
            "rq1_budget_sensitivity_b6",
            "rq1_budget_sensitivity_b8",
        }
    ):
        return (
            condition == "expert_guided"
            and enabled is True
            and active_hash == EXPERT_PRIOR_SOURCE_SHA256
        )
    return False


def _sensitivity_protocol_valid(plan: FormalCampaignPlan) -> bool:
    """Accept only the five prespecified non-default OFAT interventions."""
    panel = plan.evaluation_panel
    axis = panel.get("sensitivity_axis")
    value = panel.get("sensitivity_value")
    system_id = panel.get("comparison_system_id")
    seeded = plan.seeded_repair_protocol
    if panel.get("population_id") == "advisor-research-v1":
        common = (
            seeded.initial_width == 3
            and seeded.repairs_per_branch == 2
            and panel.get("sensitivity_design")
            == "prespecified_one_factor_at_a_time"
            and panel.get("evidence_tier") == "diagnostic"
            and panel.get("result_pooling_rule")
            == "never_pool_sensitivity_with_confirmatory"
            and len(plan.workloads) == 35
        )
        if not common:
            return False
        if axis == "repair_slack":
            return (
                value in {2, 6}
                and system_id == "atsolver"
                and plan.horizon == value
                and plan.best_of_n_width == 3
                and seeded.frontier_width == 2
            )
        if axis == "best_of_n_width":
            return (
                value in {6, 12}
                and system_id == "expert_guided_best_of_n"
                and plan.horizon == 3
                and plan.best_of_n_width == value
                and seeded.frontier_width == 2
            )
        if axis == "frontier_width":
            return (
                value == 3
                and system_id == "best_of_n_seeded_atsolver"
                and plan.horizon == 3
                and plan.best_of_n_width == 3
                and seeded.frontier_width == value
            )
        return False
    common_defaults = (
        seeded.initial_width == 8
        and seeded.repairs_per_branch == 2
        and plan.evaluation_panel.get("sensitivity_design")
        == "prespecified_one_factor_at_a_time"
        and plan.evaluation_panel.get("evidence_tier") == "diagnostic"
        and plan.evaluation_panel.get("result_pooling_rule")
        == "never_pool_sensitivity_with_confirmatory"
    )
    if not common_defaults:
        return False
    if axis == "repair_slack":
        return (
            value in {2, 6}
            and system_id == "atsolver"
            and plan.horizon == value
            and plan.best_of_n_width == 8
            and seeded.frontier_width == 2
        )
    if axis == "best_of_n_width":
        return (
            value in {4, 12}
            and system_id == "expert_guided_best_of_n"
            and plan.horizon == 4
            and plan.best_of_n_width == value
            and seeded.frontier_width == 2
        )
    if axis == "frontier_width":
        return (
            value == 4
            and system_id == "best_of_n_seeded_atsolver"
            and plan.horizon == 4
            and plan.best_of_n_width == 8
            and seeded.frontier_width == value
        )
    return False


def _rq1_matched_feedback_valid(plan: FormalCampaignPlan) -> bool:
    """Validate the exact paired four-call feedback intervention."""
    panel = plan.evaluation_panel
    if panel.get("population_id") == "advisor-research-v1":
        identity = _workload_id_set_sha256(plan)
        required_matched_dimensions = {
            "workload_contract",
            "initial_public_workload_card",
            "frozen_provider_model",
            "system_authority",
            "typed_action_schema",
            "decoding_configuration",
            "proposal_budget",
            "trusted_execution_budget",
        }
        if panel.get("comparison_protocol") == "rq1_budget_sensitivity_v1":
            budget = panel.get("sensitivity_value")
            return (
                budget in {2, 6}
                and plan.horizon == budget
                and plan.best_of_n_width == budget
                and plan.rq1_arms
                == ["independent_best_of_n", "structured_free_parent"]
                and len(plan.workloads) == 35
                and all(item.research_questions == ["RQ1"] for item in plan.workloads)
                and all(
                    item.workload.contract.regime == "S"
                    and item.workload.contract.proposal_budget == budget
                    and item.workload.contract.trusted_execution_budget == budget
                    and item.workload.contract.search_stopping_rule == "fixed_horizon"
                    for item in plan.workloads
                )
                and panel.get("candidate_budget_per_arm") == budget
                and panel.get("sensitivity_grid") == [2, 3, 6]
                and panel.get("confirmatory_default") == 3
                and panel.get("selection_rule")
                == "same_primary_rq1_workloads_recontracted_by_budget_only_v1"
                and panel.get("primary_claim_eligible") is False
                and panel.get("result_pooling_rule")
                == "never_pool_budget_sensitivity_with_primary_rq1"
                and panel.get("no_hidden_rescue") is True
            )
        return (
            panel.get("comparison_protocol") == "rq1_matched_feedback_v3"
            and plan.horizon == 3
            and plan.best_of_n_width == 3
            and plan.rq1_arms
            == [
                "one_shot",
                "independent_best_of_n",
                "state_only_sequential",
                "scalar_sequential",
                "structured_free_parent",
            ]
            and len(plan.workloads) == 35
            and all(item.research_questions == ["RQ1"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "S"
                and item.workload.contract.proposal_budget == 3
                and item.workload.contract.trusted_execution_budget == 3
                and item.workload.contract.search_stopping_rule == "fixed_horizon"
                for item in plan.workloads
            )
            and panel.get("candidate_budget_per_arm") == 3
            and panel.get("selection_rule")
            == "complete_advisor_research_v1_population_no_outcome_filter_v1"
            and panel.get("prespecified_panel_identity_sha256") == identity
            and panel.get("matched_prompt_protocol")
            == "shared_matched_rq1_instruction_v1"
            and set(panel.get("matched_dimensions") or [])
            == required_matched_dimensions
            and panel.get("fixed_horizon_evaluation") is True
            and panel.get("accepted_incumbent_retained") is True
            and panel.get("deployment_early_stop_reported_separately") is True
            and panel.get("expert_prior_condition") == "expert_guided"
            and panel.get("expert_prior_enabled") is True
            and panel.get("expert_prior_sha256") == EXPERT_PRIOR_SOURCE_SHA256
            and panel.get("no_hidden_rescue") is True
        )
    if panel.get("comparison_protocol") == "rq1_matched_feedback_v1":
        return (
            plan.horizon == 4
            and plan.best_of_n_width == 4
            and plan.rq1_arms == ["independent_best_of_n", "structured_free_parent"]
            and all(item.research_questions == ["RQ1"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "S"
                and item.workload.contract.proposal_budget >= 4
                and item.workload.contract.trusted_execution_budget >= 4
                for item in plan.workloads
            )
            and panel.get("candidate_budget_per_arm") == 4
            and panel.get("selection_rule")
            == "contract_budget_at_least_four_only_no_outcome_selection"
            and panel.get("expert_prior_condition") == "expert_guided"
            and panel.get("expert_prior_enabled") is True
            and panel.get("expert_prior_sha256") == EXPERT_PRIOR_SOURCE_SHA256
            and panel.get("no_hidden_rescue") is True
        )
    if panel.get("comparison_protocol") == "rq1_budget_sensitivity_v1":
        budget = panel.get("sensitivity_value")
        return (
            budget in {2, 8}
            and plan.horizon == budget
            and plan.best_of_n_width == budget
            and plan.rq1_arms
            == ["independent_best_of_n", "structured_free_parent"]
            and len(plan.workloads) == 198
            and all(item.research_questions == ["RQ1"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "S"
                and item.workload.contract.proposal_budget == budget
                and item.workload.contract.trusted_execution_budget == budget
                and item.workload.contract.search_stopping_rule == "fixed_horizon"
                for item in plan.workloads
            )
            and panel.get("candidate_budget_per_arm") == budget
            and panel.get("sensitivity_grid") == [2, 4, 8]
            and panel.get("confirmatory_default") == 4
            and panel.get("primary_claim_eligible") is False
            and panel.get("no_hidden_rescue") is True
        )
    if panel.get("comparison_protocol") == "rq1_original_budget_breadth_v1":
        budget_counts: dict[int, int] = {}
        for item in plan.workloads:
            contract = item.workload.contract
            if contract.proposal_budget != contract.trusted_execution_budget:
                return False
            budget_counts[contract.proposal_budget] = (
                budget_counts.get(contract.proposal_budget, 0) + 1
            )
        return (
            plan.horizon == 4
            and plan.best_of_n_width == 4
            and plan.rq1_arms
            == ["independent_best_of_n", "structured_free_parent"]
            and len(plan.workloads) == 454
            and budget_counts == {2: 64, 3: 192, 4: 198}
            and all(item.research_questions == ["RQ1"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "S"
                and item.workload.contract.search_stopping_rule == "fixed_horizon"
                for item in plan.workloads
            )
            and panel.get("per_workload_budget_from_original_contract") is True
            and panel.get("primary_claim_eligible") is False
            and panel.get("no_hidden_rescue") is True
        )
    tolerances = {
        item.workload.contract.target_tolerance for item in plan.workloads
    }
    memory_limits = {
        item.workload.contract.peak_memory_bytes for item in plan.workloads
    }
    action_timeouts = {
        item.workload.contract.per_action_timeout_sec for item in plan.workloads
    }
    required_matched_dimensions = {
        "workload_contract",
        "initial_public_workload_card",
        "frozen_provider_model",
        "system_authority",
        "typed_action_schema",
        "decoding_configuration",
        "proposal_budget",
        "trusted_execution_budget",
    }
    common = (
        plan.horizon == 4
        and plan.best_of_n_width == 4
        and plan.rq1_arms
        == [
            "one_shot",
            "independent_best_of_n",
            "state_only_sequential",
            "scalar_sequential",
            "structured_free_parent",
        ]
        and all(item.research_questions == ["RQ1"] for item in plan.workloads)
        and all(
            item.workload.contract.regime == "S"
            and item.workload.contract.proposal_budget == 4
            and item.workload.contract.trusted_execution_budget == 4
            and item.workload.contract.search_stopping_rule == "fixed_horizon"
            for item in plan.workloads
        )
        and len(memory_limits) >= 2
        and len(action_timeouts) >= 2
        and panel.get("candidate_budget_per_arm") == 4
        and panel.get("primary_contrast")
        == "structured_free_parent_vs_independent_best_of_n"
        and panel.get("matched_prompt_protocol")
        == "shared_matched_rq1_instruction_v1"
        and set(panel.get("matched_dimensions") or [])
        == required_matched_dimensions
        and panel.get("fixed_horizon_evaluation") is True
        and panel.get("accepted_incumbent_retained") is True
        and panel.get("deployment_early_stop_reported_separately") is True
        and set(panel.get("target_tolerance_strata") or []) == tolerances
        and panel.get("expert_prior_condition") == "expert_guided"
        and panel.get("expert_prior_enabled") is True
        and panel.get("expert_prior_sha256") == EXPERT_PRIOR_SOURCE_SHA256
        and panel.get("no_hidden_rescue") is True
    )
    if panel.get("comparison_protocol") == "rq1_matched_feedback_v3":
        return (
            common
            and len(plan.workloads) == 198
            and _workload_id_set_sha256(plan) == PRIMARY_S198_WORKLOAD_IDS_SHA256
            and panel.get("prespecified_panel_identity_sha256")
            == PRIMARY_S198_WORKLOAD_IDS_SHA256
            and panel.get("evidence_tier") == "confirmatory_mechanism"
            and tolerances == {1e-8}
            and panel.get("selection_rule")
            == "original_s_contract_budget_exactly_four_no_outcome_filter_v1"
        )
    return (
        common
        and len(tolerances) >= 2
        and panel.get("selection_rule")
        == "all_prespecified_s_workloads_common_b4_no_outcome_filter_v1"
    )


def _native_plan_violations(
    *, plan: FormalCampaignPlan, repo_root: Path, mode: PreflightMode
) -> list[str]:
    platforms = {
        item.workload.contract.execution_platform for item in plan.workloads
    }
    if "autopcg_native_v1" not in platforms:
        return []
    violations: list[str] = []
    if platforms != {"autopcg_native_v1"}:
        violations.append("mixed_execution_platforms")
    for item in plan.workloads:
        contract = item.workload.contract
        if set(contract.available_backends) - {
            "hypre_native_session",
            "superlu_serial_session",
        }:
            violations.append("unsupported_native_backend")
        if contract.memory_contract_scope != "workload_retained_rss":
            violations.append("native_memory_scope_mismatch")
        if contract.time_contract_scope != "numerical_lifecycle":
            violations.append("native_time_scope_mismatch")
        if item.fixed_action is not None:
            fixed_action_error = fixed_action_contract_violation(
                item.fixed_action,
                contract,
            )
            if fixed_action_error is not None:
                violations.append(
                    f"native_fixed_action_contract_invalid:{fixed_action_error}"
                )
    if "superlu_mt" in plan.model_dump_json():
        violations.append("superlu_mt_forbidden")
    binding = dict(plan.evaluation_panel.get("native_driver_binding") or {})
    if mode in {"calibration", "formal"} and not binding:
        violations.append("native_driver_binding_missing")
    if binding:
        try:
            settings = NativeDriverSettings.from_environment(repo_root)
            settings.validate_for_backends(
                sorted(
                    {
                        backend
                        for item in plan.workloads
                        for backend in item.workload.contract.available_backends
                    }
                )
            )
            validate_native_driver_binding(binding, settings)
        except (OSError, RuntimeError, ValueError) as exc:
            violations.append(f"native_runtime_binding_invalid:{type(exc).__name__}")
    formal_resources_required = (
        mode in {"calibration", "formal"}
        or plan.evaluation_panel.get("formal_native_resources_required") is True
    )
    if formal_resources_required:
        if platform.system() != "Linux":
            violations.append("native_formal_linux_required")
        if os.environ.get("ATSOLVER_NATIVE_RESOURCE_MODE") != "formal":
            violations.append("native_formal_resource_mode_missing")
    return sorted(set(violations))


def _rq3_m_primary_protocol_valid(plan: FormalCampaignPlan) -> bool:
    panel = plan.evaluation_panel
    active = dict(panel.get("active_agent_arms") or {}).get("RQ3_M")
    rhs_counts = {
        item.workload.contract.rhs_count for item in plan.workloads
    }
    if panel.get("population_id") == "advisor-research-v1":
        return (
            len(plan.workloads) == 105
            and panel.get("base_problem_count") == 35
            and active
            == [
                "package_default",
                "frozen_expert_break_even",
                "supervised_ranker",
                "model_based_search",
                "one_shot_lifecycle_aware",
                "atsolver",
                "rebuild_every_rhs",
            ]
            and all(item.research_questions == ["RQ3_M"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "M"
                and item.workload.contract.proposal_budget == 3
                and item.workload.contract.trusted_execution_budget == 3
                for item in plan.workloads
            )
            and rhs_counts == {2, 8, 32}
            and panel.get("rhs_count_grid") == [2, 8, 32]
            and panel.get("setup_classes")
            == ["none", "ilu", "fsai", "amg", "direct"]
            and panel.get("matched_search_arms")
            == [
                "frozen_expert_break_even",
                "supervised_ranker",
                "model_based_search",
                "atsolver",
            ]
            and panel.get("candidate_budget_for_search_arms") == 3
            and panel.get("primary_contrast")
            == "atsolver_vs_frozen_expert_break_even"
            and panel.get("complete_batch_feasibility_primary") is True
            and plan.sequential_atsolver_protocol is not None
        )
    return (
        bool(plan.workloads)
        and active == PRIMARY_RQ3_M_ARMS
        and all(item.research_questions == ["RQ3_M"] for item in plan.workloads)
        and all(
            item.workload.contract.regime == "M"
            and item.workload.contract.proposal_budget == 4
            and item.workload.contract.trusted_execution_budget == 4
            and item.workload.contract.search_stopping_rule == "fixed_horizon"
            for item in plan.workloads
        )
        and rhs_counts == {2, 4, 8, 16, 32}
        and panel.get("rhs_count_grid") == [2, 4, 8, 16, 32]
        and panel.get("setup_classes") == ["none", "ilu", "fsai", "amg", "direct"]
        and panel.get("matched_search_arms")
        == [
            "frozen_expert_break_even",
            "supervised_ranker",
            "model_based_search",
            "atsolver",
        ]
        and panel.get("candidate_budget_for_search_arms") == 4
        and panel.get("primary_contrast")
        == "atsolver_vs_frozen_expert_break_even"
        and panel.get("complete_batch_feasibility_primary") is True
        and plan.sequential_atsolver_protocol is not None
    )


def _rq2_fixed_parent_protocol_valid(plan: FormalCampaignPlan) -> bool:
    panel = plan.evaluation_panel
    provenance_groups = {
        provenance
        for item in plan.workloads
        for provenance in item.workload.provenance_sha256s
    }
    fixed_actions_match = all(
        item.fixed_action is not None
        and item.fixed_action.model_dump(mode="json")
        == native_rq2_fixed_parent_action(
            item.workload.contract
        ).model_dump(mode="json")
        for item in plan.workloads
    )
    if panel.get("population_id") == "advisor-research-v1":
        return (
            len(plan.workloads) == 35
            and panel.get("prespecified_panel_identity_sha256")
            == _workload_id_set_sha256(plan)
            and panel.get("evidence_tier")
            == "confirmatory_mechanism_after_placebo_binding"
            and len(provenance_groups) == 32
            and all(item.research_questions == ["RQ2_F2"] for item in plan.workloads)
            and all(
                item.workload.contract.regime == "S"
                and item.workload.contract.proposal_budget == 3
                and item.workload.contract.trusted_execution_budget == 3
                for item in plan.workloads
            )
            and fixed_actions_match
            and plan.f2_eligibility_rule == "prespecified_parent_failure"
            and panel.get("candidate_parent_count") == 35
            and panel.get("candidate_parent_provenance_group_count") == 32
            and panel.get("candidate_parent_population")
            == "complete_advisor_research_v1_population_before_parent_outcomes"
            and panel.get("fixed_parent_protocol")
            == "native_gmres_none_max_iter_2_v1"
            and panel.get("fixed_parent_selection")
            == "all_advisor_research_v1_single_rhs_contracts_before_parent_outcomes"
            and panel.get("fixed_parent_artifact_protocol")
            == "execute_once_then_hash_bind_and_freeze_before_any_child_call_v1"
            and panel.get("parent_terminal_exclusion_rule")
            == "trusted_stop_recommended_true_v1"
            and panel.get("primary_endpoint") == "child_trusted_acceptance"
            and panel.get("primary_effect_measure") == "paired_risk_difference"
            and panel.get("intervention_arms")
            == ["none", "scalar", "structured", "placebo_structured"]
            and panel.get("no_hidden_rescue") is True
        )
    return (
        len(plan.workloads) == 198
        and _workload_id_set_sha256(plan) == PRIMARY_S198_WORKLOAD_IDS_SHA256
        and panel.get("prespecified_panel_identity_sha256")
        == PRIMARY_S198_WORKLOAD_IDS_SHA256
        and panel.get("evidence_tier")
        == "confirmatory_mechanism_after_placebo_binding"
        and len(provenance_groups) == 198
        and all(item.research_questions == ["RQ2_F2"] for item in plan.workloads)
        and all(
            item.workload.contract.regime == "S"
            and item.workload.contract.proposal_budget == 4
            and item.workload.contract.trusted_execution_budget == 4
            for item in plan.workloads
        )
        and fixed_actions_match
        and plan.f2_eligibility_rule == "prespecified_parent_failure"
        and panel.get("candidate_parent_count") == 198
        and panel.get("candidate_parent_provenance_group_count") == 198
        and panel.get("candidate_parent_population")
        == "complete_primary_rq1_s_b4_panel_before_parent_outcomes_v1"
        and panel.get("fixed_parent_protocol") == "native_gmres_none_max_iter_2_v1"
        and panel.get("fixed_parent_selection")
        == "all_original_s_contracts_with_exact_4_4_budgets_before_parent_outcomes"
        and panel.get("fixed_parent_artifact_protocol")
        == "execute_once_then_hash_bind_and_freeze_before_any_child_call_v1"
        and panel.get("parent_terminal_exclusion_rule")
        == "trusted_stop_recommended_true_v1"
        and panel.get("primary_endpoint") == "child_trusted_acceptance"
        and panel.get("primary_effect_measure") == "paired_risk_difference"
        and panel.get("no_hidden_rescue") is True
    )


def _workload_id_set_sha256(plan: FormalCampaignPlan) -> str:
    return canonical_sha256(
        sorted(item.workload.workload_id for item in plan.workloads)
    )


def _rq3_m_control_calibration_valid(plan: FormalCampaignPlan) -> bool:
    panel = plan.evaluation_panel
    expected_action_ids = [entry.action_id for entry in native_rq3_m_portfolio()]
    expected_arms = [
        f"{RQ3_M_PORTFOLIO_PROBE_PREFIX}{action_id}"
        for action_id in expected_action_ids
    ]
    active = dict(panel.get("active_agent_arms") or {}).get("RQ3_M")
    valid = (
        plan.purpose == "development_pilot"
        and bool(plan.workloads)
        and active == expected_arms
        and panel.get("portfolio_action_ids") == expected_action_ids
        and panel.get("provider_calls_expected") == 0
        and panel.get("formal_outcome_updates_forbidden") is True
        and panel.get("rhs_count_grid") == [2, 4, 8, 16, 32]
        and all(item.research_questions == ["RQ3_M"] for item in plan.workloads)
        and all(
            item.workload.contract.regime == "M"
            and item.workload.contract.proposal_budget == 1
            and item.workload.contract.trusted_execution_budget == 1
            for item in plan.workloads
        )
    )
    if not valid:
        return False
    if panel.get("population_id") == "advisor-development-v1":
        return (
            len(plan.workloads) == 35
            and panel.get("advisor_development_source_case_count") == 7
            and panel.get("advisor_development_source_family_count") == 4
        )
    return True


def _rq3_q_primary_protocol_valid(plan: FormalCampaignPlan) -> bool:
    panel = plan.evaluation_panel
    protocol = panel.get("comparison_protocol")
    active = dict(panel.get("active_agent_arms") or {}).get("RQ3_Q")
    if protocol == "rq3_q_native_lifecycle_v3":
        expected = [
            "cold_static",
            "warm_start",
            "policy_carryover",
            "carryover_prespecified_rebuild",
            "cross_matrix_setup_reuse",
            "setup_reuse_krylov_recycling",
            "joint_structured",
        ]
        eligibility_rule = (
            "outcome_blind_fixed_dimension_and_every_consecutive_operator_changed"
        )
        transition_mode = "all_changed"
        excluded_key = "excluded_mixed_transition_workload_count"
    elif protocol == "rq3_q_policy_transition_v2":
        expected = [
            "cold_static",
            "warm_start",
            "policy_carryover",
            "carryover_prespecified_rebuild",
            "joint_structured",
        ]
        eligibility_rule = (
            "outcome_blind_fixed_dimension_with_both_identical_and_changed_transitions"
        )
        transition_mode = "mixed"
        excluded_key = "excluded_all_changed_workload_count"
    else:
        return False
    if (
        not plan.workloads
        or active != expected
        or panel.get("workload_eligibility_rule")
        != eligibility_rule
        or panel.get("eligible_q_workload_count") != len(plan.workloads)
        or panel.get("source_q_workload_count")
        != len(plan.workloads)
        + int(panel.get("excluded_identical_operator_workload_count") or 0)
        + int(panel.get(excluded_key) or 0)
    ):
        return False
    if panel.get("population_id") == "advisor-research-v1":
        expected_shifts = (
            [0.0, 1.0e-5, 1.0e-4, 1.0e-3]
            if transition_mode == "all_changed"
            else [0.0, 0.0, 1.0e-3, 1.0e-3]
        )
        if (
            len(plan.workloads) != 35
            or panel.get("advisor_population_sequence_protocol")
            != "checksum_verified_source_matrix_relative_diagonal_shift_v1"
            or len(panel.get("advisor_q_source_case_ids") or []) != 35
            or panel.get("advisor_q_shift_grid") != expected_shifts
            or panel.get("population_scope") != "all_35_advisor_research_workloads"
            or panel.get("population_workload_count") != 35
            or panel.get("prespecified_panel_identity_sha256")
            != canonical_sha256(sorted(panel.get("advisor_q_source_case_ids") or []))
            or int(panel.get("excluded_identical_operator_workload_count") or 0)
            != 0
            or int(panel.get(excluded_key) or 0) != 0
        ):
            return False
    for item in plan.workloads:
        workload = item.workload
        if workload.contract.regime != "Q" or item.research_questions != ["RQ3_Q"]:
            return False
        summary = build_operator_transition_summary(
            [materialize_case(spec) for spec in workload.case_specs]
        )
        transition_count = workload.contract.system_count - 1
        identical = int(summary["identical_operator_transition_count"])
        changed = int(summary["changed_operator_transition_count"])
        transition_valid = (
            identical == 0 and changed == transition_count
            if transition_mode == "all_changed"
            else identical > 0
            and changed > 0
            and identical + changed == transition_count
        )
        if not summary["dimension_consistent"] or not transition_valid:
            return False
        if panel.get("population_id") == "advisor-research-v1":
            observed_shifts = [
                spec.params.get("operator_diagonal_shift_relative")
                for spec in workload.case_specs
            ]
            source_ids = {
                spec.params.get("q_source_workload_id")
                for spec in workload.case_specs
            }
            if observed_shifts != expected_shifts or len(source_ids) != 1:
                return False
    if panel.get("population_id") == "advisor-research-v1":
        observed_sources = sorted(
            item.workload.case_specs[0].params.get("q_source_workload_id")
            for item in plan.workloads
        )
        if observed_sources != sorted(panel.get("advisor_q_source_case_ids") or []):
            return False
    return True


def _rq3_q_secondary_protocol_valid(plan: FormalCampaignPlan) -> bool:
    """Validate preserved historical Q extension plans without promoting them.

    The final study no longer dispatches this helper.  It remains for the
    archived native-plan builders, which use the old two-source protocol and
    must not silently inherit the C5 full-population requirements.
    """

    panel = plan.evaluation_panel
    protocol = panel.get("comparison_protocol")
    active = dict(panel.get("active_agent_arms") or {}).get("RQ3_Q")
    if protocol == "rq3_q_native_lifecycle_v2":
        expected = [
            "cold_static", "warm_start", "policy_carryover",
            "carryover_prespecified_rebuild", "cross_matrix_setup_reuse",
            "setup_reuse_krylov_recycling", "joint_structured",
        ]
        eligibility_rule = "outcome_blind_fixed_dimension_and_every_consecutive_operator_changed"
        shifts = [0.0, 1.0e-5, 1.0e-4, 1.0e-3]
        excluded_key = "excluded_mixed_transition_workload_count"
    elif protocol == "rq3_q_policy_transition_v1":
        expected = [
            "cold_static", "warm_start", "policy_carryover",
            "carryover_prespecified_rebuild", "joint_structured",
        ]
        eligibility_rule = "outcome_blind_fixed_dimension_with_both_identical_and_changed_transitions"
        shifts = [0.0, 0.0, 1.0e-3, 1.0e-3]
        excluded_key = "excluded_all_changed_workload_count"
    else:
        return False
    if (
        active != expected
        or panel.get("workload_eligibility_rule") != eligibility_rule
        or panel.get("eligible_q_workload_count") != len(plan.workloads)
        or panel.get("source_q_workload_count")
        != len(plan.workloads)
        + int(panel.get("excluded_identical_operator_workload_count") or 0)
        + int(panel.get(excluded_key) or 0)
    ):
        return False
    if panel.get("population_id") == "advisor-research-v1":
        return (
            len(plan.workloads) == 2
            and panel.get("advisor_q_source_case_ids") == ["ss-bcsstk17", "ss-venkat25"]
            and panel.get("advisor_q_shift_grid") == shifts
        )
    return bool(plan.workloads)


def _timeouts_valid(plan: FormalCampaignPlan) -> bool:
    for item in plan.workloads:
        contract = item.workload.contract
        deadline = contract.workload_deadline_sec
        if deadline is None:
            return False
        if contract.workload_deadline_scope == "end_to_end_orchestration":
            if plan.worker_timeout_sec <= deadline:
                return False
            if (
                plan.provider.provider in _LIVE_KEY_ENV_NAMES
                and plan.provider.timeout_sec > deadline
            ):
                return False
        if contract.per_action_timeout_sec is None or contract.per_action_timeout_sec > deadline:
            return False
    return True


def _pilot_scale_coverage(rows: list[dict[str, Any]], used: set[str]) -> dict[str, Any]:
    """Check resource scale without exposing evaluation matrices to pilot tuning."""
    pilot_rows = [row for row in rows if row.get("benchmark_spec_sha256") in used]
    evaluation_rows = [row for row in rows if row.get("split") == "formal_evaluation"]

    def maxima(selected: list[dict[str, Any]]) -> tuple[int, int]:
        if not selected:
            return 0, 0
        return (
            max(int(row.get("shape", [0])[0]) for row in selected),
            max(int(row.get("nnz", 0)) for row in selected),
        )

    pilot_max_n, pilot_max_nnz = maxima(pilot_rows)
    evaluation_max_n, evaluation_max_nnz = maxima(evaluation_rows)
    return {
        "pilot_max_n": pilot_max_n,
        "pilot_max_nnz": pilot_max_nnz,
        "evaluation_max_n": evaluation_max_n,
        "evaluation_max_nnz": evaluation_max_nnz,
        "dimension_covered": pilot_max_n >= evaluation_max_n > 0,
        "nnz_covered": pilot_max_nnz >= evaluation_max_nnz > 0,
    }


def _secret_paths(root: Path) -> list[str]:
    findings: list[str] = []
    ignored = {".git", ".venv", "__pycache__", "outputs", "formal_results"}
    suffixes = {".py", ".json", ".md", ".txt", ".toml", ".yaml", ".yml", ".sh", ".env", ".example"}
    for path in root.rglob("*"):
        if not path.is_file() or any(part in ignored for part in path.parts):
            continue
        if path.suffix.lower() not in suffixes and path.name != ".env.example":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            findings.append(str(path.relative_to(root)))
    return sorted(findings)


def _append(checks: list[dict[str, Any]], check_id: str, passed: bool, detail: str) -> None:
    checks.append(_check(check_id, passed, detail))


def _check(check_id: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"check_id": check_id, "status": "pass" if passed else "fail", "detail": detail}


def _report(
    mode: PreflightMode,
    plan_path: Path,
    checks: list[dict[str, Any]],
    estimate: dict[str, Any] | None,
) -> dict[str, Any]:
    failures = [item for item in checks if item["status"] == "fail"]
    return {
        "status": "pass" if not failures else "fail",
        "mode": mode,
        "plan": str(plan_path),
        "passed": len(checks) - len(failures),
        "total": len(checks),
        "checks": checks,
        "cost_estimate": estimate,
    }

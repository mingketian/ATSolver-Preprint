#!/usr/bin/env python3
"""Bind a current-hash four-workload development pilot to native execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan, load_campaign_plan
from agentic_solver.formal_protocol.arm_selection import (
    FINAL_NATIVE_PILOT_RQ1_ARMS,
    FINAL_NATIVE_PILOT_RQ3_ARMS,
)
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.native_protocol import (
    bind_workload_plan_to_native_platform,
)
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol

from build_final_core_comparison_plans import (
    _native_driver_binding,
    _native_driver_binding_from_plan,
)


LIVE_NATIVE_PILOT_ACTIVE_ARMS = {
    "RQ3_M": FINAL_NATIVE_PILOT_RQ3_ARMS,
    "RQ3_Q": FINAL_NATIVE_PILOT_RQ3_ARMS,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--source-population", type=Path, required=True)
    parser.add_argument("--evaluation-population", type=Path, required=True)
    parser.add_argument("--provider-timeout-sec", type=float, default=90.0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="registered repetition labels; MiniMax does not support request-level seeding",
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
    parser.add_argument("--native-binding-source-plan", type=Path, default=None)
    parser.add_argument(
        "--method-protocol-source-plan",
        type=Path,
        default=None,
        help="current-hash core plan supplying the exact ATSolver search protocols",
    )
    args = parser.parse_args(argv)
    if args.provider_timeout_sec <= 0.0:
        raise ValueError("--provider-timeout-sec must be positive")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must contain unique repetition labels")

    source = load_campaign_plan(args.source_plan, require_frozen=False)
    if source.purpose != "development_pilot" or source.status != "draft":
        raise ValueError("source plan must be a draft development pilot")
    if _regime_counts(source.workloads) != {"S": 2, "M": 1, "Q": 1}:
        raise ValueError("source pilot must contain exactly two S, one M, and one Q workload")
    method_source = (
        load_campaign_plan(args.method_protocol_source_plan, require_frozen=False)
        if args.method_protocol_source_plan is not None
        else source
    )
    if args.method_protocol_source_plan is not None and (
        method_source.protocol_sha256 != args.protocol_sha256
    ):
        raise ValueError("method protocol source must match --protocol-sha256")
    seeded_protocol = method_source.seeded_repair_protocol.model_copy(
        update={"scheduling_rule": "shared_sequential_full_history_v1"}
    )
    sequential_protocol = (
        method_source.sequential_atsolver_protocol or default_sequential_protocol()
    )
    method_protocol_source_plan_sha256 = str(
        source.evaluation_panel.get("method_protocol_source_plan_sha256")
        or method_source.plan_sha256
    )
    source_population = _load_population(args.source_population)
    evaluation_population = _load_population(args.evaluation_population)
    selected_source, excluded = _exclude_evaluation_matrix_overlap(
        source,
        source_population=source_population,
        evaluation_population=evaluation_population,
    )
    native_binding = (
        _native_driver_binding_from_plan(args.native_binding_source_plan)
        if args.native_binding_source_plan is not None
        else _native_driver_binding(
            args.hypre_build_receipt,
            args.superlu_build_receipt,
        )
    )
    selected = [
        bind_workload_plan_to_native_platform(
            item,
            environment_fingerprint_sha256=str(
                native_binding["environment_fingerprint_sha256"]
            ),
            backend_versions=dict(native_binding["backend_versions"]),
        )
        for item in selected_source.workloads
    ]
    provider_free_smoke = source.provider.provider == "scripted"
    source_plan_sha256 = str(
        source.evaluation_panel.get("source_pilot_plan_sha256")
        or source.plan_sha256
    )
    panel = {
        **dict(source.evaluation_panel),
        "comparison_protocol": "native_four_workload_development_pilot_v1",
        "evidence_tier": "development",
        "pilot_role": (
            "provider_free_native_mechanics"
            if provider_free_smoke
            else source.evaluation_panel.get(
                "pilot_role", "live_provider_and_agent_mechanics"
            )
        ),
        "source_pilot_plan_sha256": source_plan_sha256,
        "selection_rule": "inherited_from_hash_bound_development_split_pilot",
        "evaluation_disjoint_selection": {
            "identity_key": "matrix_sha256",
            "excluded_provenance_sha256s": excluded,
            "source_population_sha256": formal_population_identity_sha256(
                source_population
            ),
            "evaluation_population_sha256": formal_population_identity_sha256(
                evaluation_population
            ),
        },
        "execution_platform": "autopcg_native_v1",
        "native_driver_binding": native_binding,
        "implementation_sha256": args.protocol_sha256,
        "method_protocol_source_plan_sha256": method_protocol_source_plan_sha256,
        "formal_native_resources_required": not provider_free_smoke,
        "result_pooling_rule": "never_pool_development_pilot_with_efficacy",
    }
    if provider_free_smoke:
        q_controls = [
            "cold_static",
            "warm_start",
            "cross_matrix_setup_reuse",
            "setup_reuse_krylov_recycling",
        ]
        panel["active_agent_arms"] = {
            "RQ3_M": [
                "native_setup_per_rhs",
                "native_full_batch",
                "native_full_batch_verified_rhs_warm_start",
            ],
            "RQ3_Q": q_controls,
        }
        panel["numerical_calibration_execution_design"] = {
            "S": ["package_default"],
            "M": [
                "native_setup_per_rhs",
                "native_full_batch",
                "native_full_batch_verified_rhs_warm_start",
            ],
            "Q": q_controls,
        }
    else:
        panel["active_agent_arms"] = LIVE_NATIVE_PILOT_ACTIVE_ARMS
        panel["expert_prior_condition"] = "expert_guided"
        panel["expert_prior_enabled"] = True
        panel["expert_prior_sha256"] = EXPERT_PRIOR_SOURCE_SHA256
        panel["pilot_system_scope"] = "final_native_systems_only"
    pilot = bind_campaign_plan(
        source.model_copy(
            update={
                "plan_id": "final-native-four-workload-development-pilot",
                "status": "draft",
                "purpose": "development_pilot",
                "protocol_sha256": args.protocol_sha256,
                "provider": source.provider.model_copy(
                    update={"timeout_sec": args.provider_timeout_sec}
                ),
                "workloads": selected,
                "horizon": method_source.horizon,
                "best_of_n_width": method_source.best_of_n_width,
                "seeded_repair_protocol": seeded_protocol,
                "rq1_arms": (
                    ["package_default"]
                    if provider_free_smoke
                    else FINAL_NATIVE_PILOT_RQ1_ARMS
                ),
                "seeds": list(args.seeds),
                "sequential_atsolver_protocol": (
                    None
                    if provider_free_smoke
                    else sequential_protocol
                ),
                "single_tune_funnel_protocol": None,
                "bootstrap_samples": 10_000,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "native_four_workload_development_pilot_v2",
            }
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(pilot.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": pilot.plan_sha256,
                "source_plan_sha256": source_plan_sha256,
                "regime_counts": _regime_counts(selected),
            },
            sort_keys=True,
        )
    )
    return 0


def _load_population(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    violations = formal_population_violations(
        payload,
        allowed_statuses={"pass", "ready_for_review", "frozen"},
    )
    if violations:
        raise ValueError(f"invalid population {path}: {violations[:5]}")
    formal_population_identity_sha256(payload)
    return payload


def _exclude_evaluation_matrix_overlap(source, *, source_population: dict, evaluation_population: dict):
    source_rows = {
        str(row["benchmark_spec_sha256"]): row
        for row in source_population["rows"]
    }
    evaluation_matrices = {
        str(row["matrix_sha256"])
        for row in evaluation_population["rows"]
        if row["split"] == "formal_evaluation"
    }
    selected = []
    excluded: list[str] = []
    for item in source.workloads:
        workload = item.workload
        if len(workload.case_specs) != len(workload.provenance_sha256s):
            raise ValueError(f"pilot provenance is misaligned: {workload.workload_id}")
        aligned = list(
            zip(workload.case_specs, workload.provenance_sha256s, strict=True)
        )
        kept = []
        for spec, provenance in aligned:
            row = source_rows.get(provenance)
            if row is None or row["split"] != "development":
                raise ValueError(f"pilot provenance is not development: {provenance}")
            if row["matrix_sha256"] in evaluation_matrices:
                excluded.append(provenance)
            else:
                kept.append((spec, provenance))
        if not kept:
            raise ValueError(f"pilot workload has no disjoint positions: {workload.workload_id}")
        if len(kept) != len(aligned) and workload.contract.regime != "Q":
            raise ValueError(
                f"non-Q pilot workload overlaps evaluation: {workload.workload_id}"
            )
        contract = workload.contract.model_copy(
            update={"system_count": len(kept)}
        )
        selected.append(
            item.model_copy(
                update={
                    "workload": workload.model_copy(
                        update={
                            "case_specs": [spec for spec, _ in kept],
                            "provenance_sha256s": [value for _, value in kept],
                            "contract": contract,
                        }
                    )
                }
            )
        )
    if _regime_counts(selected) != {"S": 2, "M": 1, "Q": 1}:
        raise ValueError("disjoint pilot lost required S/M/Q coverage")
    return source.model_copy(update={"workloads": selected}), sorted(excluded)


def _regime_counts(workloads) -> dict[str, int]:
    counts = {"S": 0, "M": 0, "Q": 0}
    for item in workloads:
        counts[item.workload.contract.regime] += 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())

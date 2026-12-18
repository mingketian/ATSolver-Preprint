#!/usr/bin/env python3
"""Run one frozen system from the core comparison protocol."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

from agentic_solver.cli import run_formal_campaign as campaign_cli
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.native_execution import (
    NativeDriverSettings,
    validate_native_driver_binding,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json


def main(argv: list[str] | None = None) -> int:
    forwarded = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args, _ = parser.parse_known_args(forwarded)
    plan = load_campaign_plan(args.plan, require_frozen=True)
    panel = plan.evaluation_panel
    if panel.get("comparison_protocol") not in {
        "core_comparison_v1",
        "matched_call_ablation_v1",
    }:
        raise SystemExit("plan is not a core-comparison plan")
    system_id = str(panel.get("comparison_system_id") or "")
    if panel.get("comparison_system_class") == "master_comparison" or not system_id:
        raise SystemExit("this wrapper runs exactly one comparison system, not the master plan")
    prompt_condition, prior_hash = _validate_prompt_binding(panel)
    _validate_sequential_policy_binding(plan, system_id)
    native_settings = _validate_native_execution_binding(plan)

    wrapper = Path(__file__).resolve()
    registration_path = args.output_dir.parent / (
        args.output_dir.name + ".FINAL_CORE_EXECUTION_VIEW.json"
    )
    atomic_write_json(
        registration_path,
        {
            "status": "registered_before_execution",
            "comparison_system_id": system_id,
            "comparison_system_class": panel.get("comparison_system_class"),
            "plan_id": plan.plan_id,
            "plan_sha256": plan.plan_sha256,
            "protocol_sha256": plan.protocol_sha256,
            "implementation_sha256": panel.get("implementation_sha256"),
            "expert_prior_condition": prompt_condition,
            "expert_prior_sha256": prior_hash,
            "best_of_n_width": plan.best_of_n_width,
            "seeded_repair_protocol": plan.seeded_repair_protocol.model_dump(mode="json"),
            "sequential_atsolver_protocol": (
                plan.sequential_atsolver_protocol.model_dump(mode="json")
                if plan.sequential_atsolver_protocol is not None
                else None
            ),
            "rq1_arms": plan.rq1_arms,
            "active_agent_arms": panel.get("active_agent_arms"),
            "execution_wrapper": str(wrapper),
            "execution_wrapper_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
            "result_pooling_rule": panel.get("result_pooling_rule"),
            "native_driver_binding": panel.get("native_driver_binding"),
            "native_resource_mode": "formal",
            "native_cgroup_parent": str(native_settings.cgroup_parent),
        },
    )
    return campaign_cli.main(forwarded)


def _validate_prompt_binding(panel: dict) -> tuple[str, str | None]:
    """Fail closed if a named prompt condition carries the wrong prior binding."""
    prompt_condition = panel.get("expert_prior_condition")
    prior_hash = panel.get("expert_prior_sha256")
    prior_enabled = panel.get("expert_prior_enabled")
    if prompt_condition == "expert_guided":
        if prior_enabled is not True or prior_hash != EXPERT_PRIOR_SOURCE_SHA256:
            raise SystemExit("Expert Prior source hash mismatch")
    elif prompt_condition in {"direct", "not_applicable"}:
        if prior_enabled is not False or prior_hash is not None:
            raise SystemExit("direct/default comparison plan must not bind an Expert Prior")
    else:
        raise SystemExit("unknown Expert Prior condition")
    return str(prompt_condition), prior_hash


def _validate_sequential_policy_binding(plan, system_id: str) -> None:
    """Require the formal plan to opt into exactly the intended search driver."""
    if plan.single_tune_funnel_protocol is not None:
        raise SystemExit("legacy single-tune funnel plans are audit-only")
    protocol = plan.sequential_atsolver_protocol
    if system_id in {"atsolver", "best_of_n_seeded_atsolver"}:
        if protocol is None:
            raise SystemExit(
                "ATSolver-family plan must explicitly bind sequential_atsolver_protocol"
            )
        return
    if protocol is not None:
        raise SystemExit(
            "non-ATSolver core plan must set sequential_atsolver_protocol to null"
        )


def _validate_native_execution_binding(plan) -> NativeDriverSettings:
    if os.environ.get("ATSOLVER_NATIVE_RESOURCE_MODE") != "formal":
        raise SystemExit(
            "final native efficacy requires ATSOLVER_NATIVE_RESOURCE_MODE=formal"
        )
    if any(
        item.workload.contract.execution_platform != "autopcg_native_v1"
        for item in plan.workloads
    ):
        raise SystemExit("final core plan mixes native and legacy execution platforms")
    binding = dict(plan.evaluation_panel.get("native_driver_binding") or {})
    if binding.get("execution_platform") != "autopcg_native_v1":
        raise SystemExit("native driver binding is missing from the final core plan")
    repository_root = Path(__file__).resolve().parents[1]
    settings = NativeDriverSettings.from_environment(repository_root)
    backends = sorted(
        {
            backend
            for item in plan.workloads
            for backend in item.workload.contract.available_backends
        }
    )
    settings.validate_for_backends(backends)
    try:
        validate_native_driver_binding(binding, settings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return settings


if __name__ == "__main__":
    raise SystemExit(main())

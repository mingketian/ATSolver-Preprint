"""Prepare the three approved rebuttal campaigns together, without execution.

Task 2 uses the two-arm M plan; extra Task 3a controls are opt-in only. Task 4/5 consume existing records and
subsequent search/replay logs; they do not receive duplicate search plans.
This command never freezes a host, creates a provider, or executes a solver.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from agentic_solver.cli import run_rebuttal_matched as matched
from agentic_solver.cli import run_rebuttal_six_slot as six_slot
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json


CAMPAIGNS = ("task01", "m_presets", "s_parameters")
BUNDLED_CONTROL = six_slot.ROOT / "configs/rebuttal/rq3_m_control_bundle.json"


def _population(plan: dict) -> set[str]:
    return {canonical_sha256(item["case_specs"]) for item in plan["workloads"]}


def prepare_campaigns(control_bundle: Path, provider_config: Path | None = None) -> tuple[dict, dict]:
    """Construct all drafts before creating output files; enforce shared identity."""
    if not control_bundle.is_file():
        raise ValueError("The existing frozen M development bundle is required")
    plans = {
        "task01": six_slot.prepare_plan(SimpleNamespace(
            base_plan=six_slot.BASE_PLAN, repetitions=1, provider_config=provider_config,
            action_timeout=120.0, numerical_budget=900.0,
        )),
        "m_presets": matched.prepare_plan(SimpleNamespace(
            study="m-presets", repetitions=1, provider_config=provider_config,
            control_bundle=control_bundle,
        )),
        "s_parameters": matched.prepare_plan(SimpleNamespace(
            study="s-parameters", repetitions=1, provider_config=provider_config,
            control_bundle=None,
        )),
    }
    six_slot.validate_plan(plans["task01"])
    for name in ("m_presets", "s_parameters"):
        matched.validate_plan(plans[name])
    reference = plans["task01"]
    for name, plan in plans.items():
        if plan["provider"] != reference["provider"]:
            raise ValueError(f"{name}: provider settings differ; supply one shared provider config")
        if plan["source_files"] != reference["source_files"]:
            raise ValueError("Source changed during preparation; prepare again in a new directory")
        if _population(plan) != _population(reference):
            raise ValueError(f"{name}: matrix/RHS case specifications differ across campaigns")
        if plan["state"] != "draft" or plan["repetitions"] != [0]:
            raise ValueError("Only single-search draft plans are allowed")
    counts = {}
    for name, plan in plans.items():
        tasks = (six_slot.task_order if name == "task01" else matched.task_order)(plan, "formal")
        llm_arms = set(six_slot.ARMS) if name == "task01" else matched.LLM_ARMS
        counts[name] = {
            "plan_file": f"{name}_draft.json",
            "draft_sha256": canonical_sha256(plan),
            "matrix_count": len(_population(plan)),
            "workload_count": len(plan["workloads"]),
            "arms": plan["arms"],
            "searches": len(tasks),
            "logical_llm_proposals_upper_bound": sum(
                workload["contract"]["proposal_budget"] for workload, _, arm in tasks if arm in llm_arms
            ),
            "numerical_replays_upper_bound": len(tasks) * (
                plan["replay"]["warmups"] + plan["replay"]["measured_repetitions"]
            ),
        }
    if [counts[name]["searches"] for name in CAMPAIGNS] != [175, 210, 70]:
        raise ValueError("Campaign assignment counts differ from the approved single-search design")
    total_calls = sum(item["logical_llm_proposals_upper_bound"] for item in counts.values())
    if total_calls != 1575:
        raise ValueError("Logical LLM proposal budget differs from the approved design")
    summary = {
        "schema_version": "atsolver-rebuttal-preparation-v2",
        "status": "drafts_prepared_not_execution_authorized",
        "design_checks_passed": True,
        "inputs_checked": False,
        "native_environment_checked": False,
        "live_smoke_completed": False,
        "ready_for_formal_run": False,
        "source_snapshot_sha256": reference["source_snapshot_sha256"],
        "provider_config_sha256": canonical_sha256(reference["provider"]),
        "control_bundle_file_sha256": six_slot.sha_file(control_bundle),
        "campaigns": counts,
        "searches": sum(item["searches"] for item in counts.values()),
        "logical_llm_proposals_upper_bound": total_calls,
        "numerical_replays_upper_bound": sum(item["numerical_replays_upper_bound"] for item in counts.values()),
        "task04_task05": "reuse historical records and these campaigns' logs; no additional model-search plan",
        "accounting": {
            "transport_retries": "additional HTTP attempts, not included in logical proposal count",
            "smoke": "separate campaign outputs, excluded from formal results and counts above",
            "replays": "1 warmup + 5 measured per accepted selection; M replay is one whole K-RHS batch",
            "fees": "unknown unless supported by actual usage and applicable pricing evidence",
        },
    }
    return plans, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-bundle", type=Path, default=BUNDLED_CONTROL,
                        help="Frozen development bundle; defaults to the archived copy shipped with this code")
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing directories are refused")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("Output already exists; use a new directory, never overwrite earlier plans")
    plans, summary = prepare_campaigns(args.control_bundle, args.provider_config)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, plan in plans.items():
        atomic_write_json(args.output / summary["campaigns"][name]["plan_file"], plan)
    # Written last: absence of this file marks interrupted/partial preparation.
    atomic_write_json(args.output / "preparation_summary.json", summary)
    print(f"Prepared 3 draft plans in {args.output}: 455 searches, at most 1575 logical LLM proposals.")
    print("No API/solver execution. Input/native checks, host freeze, approval and live smoke remain required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

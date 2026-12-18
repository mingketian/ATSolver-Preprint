#!/usr/bin/env python3
"""Build the executable plans for contributions C2, C3 and C4.

Each contribution has a design document under
``study/four_contributions_v3/``; this turns those into campaign
plans the runner can execute. The designs are read rather than restated, so a
change there cannot silently disagree with what runs.

The three share one population — the advisor's thirty-five probed workloads —
and one contract template. What differs is which dimension is varied and what is
held fixed:

* C2 runs every advisor research workload and varies only the pixels attached
  to an otherwise byte-identical prompt.
* C3 varies the memory cap, the tolerance, or the ILU fill level, and holds the
  arms fixed.
* C4 varies what retrieved text the model receives, including a control that is
  matched in length but carries no bearing on the operator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.schemas import FormalActionProposal
from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256
from agentic_solver.formal_protocol.manifest import canonical_sha256

DESIGN_ROOT = Path("study/four_contributions_v3/designs")


def _design(name: str) -> dict:
    return json.loads((DESIGN_ROOT / name).read_text(encoding="utf-8"))


def _load_c3_formal_host_probe(path: Path | None) -> dict | None:
    """Load a complete, provider-free current-host route map for plan binding."""

    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = payload.get("artifact_sha256")
    unsigned = {
        key: value for key, value in payload.items() if key != "artifact_sha256"
    }
    if not isinstance(expected_hash, str) or expected_hash != canonical_sha256(unsigned):
        raise ValueError("C3 formal-host re-probe self hash mismatch")
    if (
        payload.get("schema_version") != "atsolver-c3-formal-host-reprobe-v1"
        or payload.get("status") != "formal_host_route_map_ready"
        or payload.get("campaign_count") != 105
        or payload.get("provider_attempt_count") != 0
        or payload.get("cap_grid_informative") is not True
    ):
        raise ValueError("C3 formal-host re-probe is not ready for plan binding")
    route_map = payload.get("formal_host_route_map")
    expected_caps = {"192", "512", "4096"}
    if not isinstance(route_map, dict) or len(route_map) != 35 or any(
        not isinstance(record, dict)
        or set(dict(record.get("routes") or {})) != expected_caps
        for record in route_map.values()
    ):
        raise ValueError("C3 formal-host route map is not a complete 35 x 3 grid")
    return payload


def _c3_research_workloads(base, design: dict):
    """Return the complete outcome-blind advisor population for C3.

    C3 changes the resource contract, not the population. Restricting it to a
    route-separation panel would make a useful diagnostic, but not a
    contribution-level result. Every teacher-selected research matrix is
    crossed with each prespecified axis value. The formal-host re-probe supplies
    the per-case route map before Gemini is called.
    """

    workloads = list(base.workloads)
    expected_count = int(design["population_workload_count"])
    if len(workloads) != expected_count:
        raise ValueError(
            "C3 population mismatch: "
            f"design requires {expected_count} workloads but base has {len(workloads)}"
        )
    return workloads


def _c2_plan(base, design: dict, implementation_sha256: str):
    channels = design["channels"]
    workloads = list(base.workloads)
    expected_count = int(design["population_workload_count"])
    if len(workloads) != expected_count:
        raise ValueError(
            "C2 population mismatch: "
            f"design requires {expected_count} workloads but base has {len(workloads)}"
        )
    workload_ids = sorted(str(item.workload.workload_id) for item in workloads)
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "c2_multimodal_channels_v2",
        "comparison_system_id": "c2_multimodal",
        "comparison_system_class": "confirmatory_multimodal_channel",
        "evidence_tier": "confirmatory_research_multimodal",
        "execution_readiness": "runnable_after_core_artifact_sealing",
        "contribution": "C2",
        "population_scope": "all_35_advisor_research_workloads",
        "population_workload_count": expected_count,
        "prespecified_panel_identity_sha256": canonical_sha256(workload_ids),
        "channels": {c["id"]: c["panels"] for c in channels},
        "primary_contrast": design["primary_contrast"],
        "ablation_contrasts": design["ablation_contrasts"],
        "design_invariant": design["design_invariant"],
        "panel_identification_protocol": design["panel_identification_protocol"],
        "panel_identification_details": design["panel_identification_details"],
        "renderer_version": design["renderer"]["version"],
        "renderer_bins": design["renderer"]["bins"],
        "renderer_resolution": design["renderer"]["resolution"],
        "cost_accounting": design["cost_accounting"],
        "result_pooling_rule": "never_pool_channels_with_the_feedback_ladder",
        "supporting_reference_arms": [],
        "supporting_feedback_arms": [],
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "contribution-c2-multimodal-channels-v2",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": [f"channel_{c['id']}" for c in channels],
                "horizon": design["budgets"]["proposal_budget"],
                "best_of_n_width": design["budgets"]["proposal_budget"],
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "c2_multimodal_channels_v2",
            }
        )
    )


def _scripted_iluk_action(fill_level: int) -> FormalActionProposal:
    """One point of the controlled ILU(k) sweep, with no model in the loop.

    ``reordering`` is written out rather than defaulted. The advisor's runner
    defaults it to 1 and this backend defaults it to 0, so a sweep that relies
    on either default would silently measure a different preconditioner on the
    two sides. It is also the setting the RCM image channels are read against.
    """

    configuration = normalize_configuration(
        {
            "solver": {"method": "gmres", "krylov_dim": 50, "max_iter": 1000},
            "preconditioner": {
                "family": "ilu",
                "ilu": {
                    "type": "bj-iluk",
                    "fill_level": fill_level,
                    "reordering": 1,
                    "tri_solve": 1,
                },
            },
        },
        trusted_spd=False,
    )

    return FormalActionProposal.model_validate({
        "kind": "action",
        "action": {
            "execution_platform": "autopcg_native_v1",
            "backend": "hypre_native_session",
            "configuration": configuration,
        },
        # A proposal is an action together with what it intends to do with the
        # setup. These are single-RHS systems, so the setup is built and used
        # once; the amortization question belongs to RQ3-M.
        "lifecycle": {
            "initial_guess": "zero",
            "setup_operation": "build",
            "krylov_recycle_dimension": 0,
            "rhs_per_setup": 1,
            "native_rhs_block_size": 1,
        },
    })


def _c3_workloads(base, design: dict, axis: str, axis_values: list):
    """The complete research population crossed with the axis being swept.

    A sweep has to reach the workload contracts. Declaring the levels in the
    evaluation panel and leaving every case at the population's default is not a
    sweep: all seven run at one operating point and the sensitivity the
    contribution claims is estimated from a single abscissa.

    Memory and tolerance are contract fields and move there. Fill is not a
    contract field but an action field, so the fill sweep pins a scripted
    ILU(k) action per level and runs at the largest memory cap, which keeps the
    fill effect from being confounded with the memory limit.
    """

    cases = _c3_research_workloads(base, design)
    expanded = []
    for item in cases:
        if axis == "memory":
            for level in axis_values:
                expanded.append(
                    _c3_point(item, f"ram{level}", {
                        "peak_memory_bytes": int(level) * 1024**2,
                        "target_tolerance": float(design["confirmatory_tolerance"]),
                    })
                )
        elif axis == "tolerance":
            for level in axis_values:
                expanded.append(
                    _c3_point(
                        item,
                        f"tol{level:g}",
                        {
                            "target_tolerance": float(level),
                            "peak_memory_bytes": (
                                int(design["confirmatory_memory_mib"]) * 1024**2
                            ),
                        },
                    )
                )
        elif axis == "fill":
            ceiling = max(design["memory_levels_mib"])
            for tolerance in design["tolerances"]:
                for level in axis_values:
                    expanded.append(
                        _c3_point(
                            item,
                            f"tol{tolerance:g}-k{level}",
                            {
                                "target_tolerance": float(tolerance),
                                "peak_memory_bytes": int(ceiling) * 1024**2,
                            },
                            fixed_action=_scripted_iluk_action(int(level)),
                        )
                    )
        else:
            raise ValueError(f"no sweep rule for axis {axis!r}")
    return expanded


def _c3_point(item, suffix: str, contract_update: dict, *,
              fixed_action: FormalActionProposal | None = None):
    provisional = item.workload.contract.model_copy(
        update={**contract_update, "contract_id": "pending-c3-contract"}
    )
    identity = json.loads(
        provisional.model_copy(update={"contract_id": ""}).model_dump_json()
    )
    contract = provisional.model_copy(
        update={"contract_id": f"native-contract::{canonical_sha256(identity)}"}
    )
    workload = item.workload.model_copy(
        update={
            "workload_id": f"{item.workload.workload_id}::{suffix}",
            "contract": contract,
        }
    )
    update: dict = {"workload": workload}
    if fixed_action is not None:
        update["fixed_action"] = fixed_action
    return item.model_copy(update=update)


def _c3_plan(
    base,
    design: dict,
    axis: str,
    implementation_sha256: str,
    *,
    formal_host_probe: dict | None = None,
):
    axis_values = {
        "memory": design["memory_levels_mib"],
        "tolerance": design["tolerances"],
        "fill": design["fill_levels"],
    }[axis]
    workloads = _c3_workloads(base, design, axis, axis_values)
    arms = design["arms"]["ram" if axis == "memory" else axis]
    axis_design = design["axis_designs"][axis]
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": f"c3_{axis}_sweep_v2",
        "comparison_system_id": f"c3_{axis}",
        "comparison_system_class": "confirmatory_resource_adaptation",
        "evidence_tier": (
            "prespecified_diagnostic_model_free"
            if axis == "fill"
            else "confirmatory_mechanism_resource_adaptation"
        ),
        "execution_readiness": (
            "runnable_after_c3_formal_host_reprobe_binding"
            if formal_host_probe is not None
            else "blocked_until_c3_formal_host_reprobe_is_bound"
        ),
        "contribution": "C3",
        "sweep_axis": axis,
        "sweep_values": axis_values,
        "population_scope": "all_35_advisor_research_workloads",
        "population_workload_count": int(design["population_workload_count"]),
        "prespecified_panel_identity_sha256": canonical_sha256(
            sorted(item.workload.workload_id for item in base.workloads)
        ),
        "workload_count": len(workloads),
        "enforcement": design["enforcement"],
        "primary_outcome": axis_design["primary_outcome"],
        "mechanism_outcome": axis_design["mechanism_outcome"],
        "primary_contrast": axis_design.get("primary_contrast"),
        "controlled_conditions": axis_design["controlled_conditions"],
        "model_in_loop": axis != "fill",
        "level_selection_rule": (
            design["level_selection_rule"] if axis == "memory" else None
        ),
        "excluded_levels": design["excluded_levels"],
        "reprobe_required_before_claim": design["reprobe_required_before_claim"],
        "historical_development_probe": design["historical_development_probe"],
        "probe": (
            dict(formal_host_probe["formal_host_route_map"])
            if formal_host_probe is not None
            else {}
        ),
        "formal_host_reprobe_artifact_sha256": (
            formal_host_probe["artifact_sha256"]
            if formal_host_probe is not None
            else None
        ),
        "formal_host_reprobe_campaign_set_sha256": (
            formal_host_probe["campaign_set_sha256"]
            if formal_host_probe is not None
            else None
        ),
        "formal_host_reprobe_historical_route_drift_count": (
            formal_host_probe["historical_route_drift_count"]
            if formal_host_probe is not None
            else None
        ),
        "result_pooling_rule": "never_pool_sweep_axes_with_each_other",
        "supporting_reference_arms": [],
        "supporting_feedback_arms": [],
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": f"contribution-c3-{axis}-sweep",
                "protocol_sha256": implementation_sha256,
                "workloads": workloads,
                "rq1_arms": list(arms),
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": f"c3_{axis}_sweep_v2",
            }
        )
    )


def _c4_plan(base, design: dict, implementation_sha256: str):
    knowledge_path = Path(design["knowledge_base"]["path"])
    static_path = Path("configs/knowledge/static-control-v1.json")
    knowledge_payload = json.loads(knowledge_path.read_text(encoding="utf-8"))
    static_payload = json.loads(static_path.read_text(encoding="utf-8"))
    panel = {
        **dict(base.evaluation_panel),
        "comparison_protocol": "c4_retrieval_channels_v1",
        "comparison_system_id": "c4_retrieval",
        "comparison_system_class": "confirmatory_retrieval",
        "evidence_tier": "confirmatory_mechanism_retrieval",
        "execution_readiness": "blocked_until_experience_bank_is_bound",
        "contribution": "C4",
        "primary_contrast": design["primary_contrast"],
        "control_contrast": design["control_contrast"],
        "experience_contrast": design["experience_contrast"],
        "experience_content_contrast": design["experience_content_contrast"],
        "primary_endpoint": design["primary_endpoint"],
        "secondary_endpoints": design["secondary_endpoints"],
        "static_text_matching_rule": design["static_text_matching_rule"],
        "experience_static_matching_rule": design[
            "experience_static_matching_rule"
        ],
        "experience_bank": design["experience_bank"],
        "shared_across_all_arms": design["shared_across_all_arms"],
        "knowledge_base": design["knowledge_base"],
        "knowledge_base_sha256": canonical_sha256(knowledge_payload),
        "knowledge_retrieval_limit": 3,
        "experience_retrieval_limit": 2,
        "static_text_path": "configs/knowledge/static-control-v1.json",
        "static_text_sha256": canonical_sha256(static_payload),
        "static_text_target_bytes": 4096,
        "static_text_serialization": "canonical_json_ascii_utf8_exact_bytes_v1",
        "expert_prior_condition": "expert_guided",
        "expert_prior_enabled": True,
        "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        "result_pooling_rule": "never_pool_retrieval_arms_with_the_feedback_ladder",
        "supporting_reference_arms": ["no_rag"],
        "supporting_feedback_arms": [],
        "active_agent_arms": {},
    }
    return bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": "contribution-c4-retrieval-channels",
                "protocol_sha256": implementation_sha256,
                "rq1_arms": [a["name"] for a in design["arms"]],
                "retrieval_limit": 2,
                "retrieval_corpus_path": None,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "c4_retrieval_channels_v1",
            }
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--implementation-sha256", required=True)
    parser.add_argument("--c3-route-audit", type=Path)
    args = parser.parse_args(argv)

    base = load_campaign_plan(args.base_plan, require_frozen=False)
    c2_design = _design("c2_multimodal_design.candidate.json")
    c3_design = _design("c3_resource_sweep.candidate.json")
    c3_probe = _load_c3_formal_host_probe(args.c3_route_audit)
    c4_design = _design("c4_retrieval_design.candidate.json")

    built = {
        "c2_multimodal_channels": _c2_plan(
            base, c2_design, args.implementation_sha256
        ),
        "c3_memory_cap_sweep": _c3_plan(
            base,
            c3_design,
            "memory",
            args.implementation_sha256,
            formal_host_probe=c3_probe,
        ),
        "c3_tolerance_sweep": _c3_plan(
            base,
            c3_design,
            "tolerance",
            args.implementation_sha256,
            formal_host_probe=c3_probe,
        ),
        "c3_fill_sweep": _c3_plan(
            base,
            c3_design,
            "fill",
            args.implementation_sha256,
            formal_host_probe=c3_probe,
        ),
        "c4_retrieval_channels": _c4_plan(base, c4_design, args.implementation_sha256),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for job_id, plan in built.items():
        path = args.output_dir / f"{job_id}.candidate.json"
        atomic_write_json(path, json.loads(plan.model_dump_json()))
        index[job_id] = {
            "path": str(path),
            "plan_sha256": plan.plan_sha256,
            "arms": list(plan.rq1_arms or []),
            "workloads": len(plan.workloads),
        }

    print(json.dumps({"generated": index}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

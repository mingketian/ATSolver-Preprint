"""Freeze the reviewed formal protocol from hash-valid pilot candidates.

This command performs promotion, not calibration. It refuses to freeze when
the development calibration cannot be reproduced exactly or when any source
candidate has been modified after its candidate hash was computed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contract_grid import verify_calibration_candidate
from agentic_solver.formal_protocol.cost_estimator import verify_cost_upper_bound_candidate
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import formal_population_violations


PROMOTED_CANDIDATES = {
    "action_registry": "action_registry.candidate.json",
    "verifier_protocol": "verifier_protocol.candidate.json",
    "arm_assignments": "arm_assignments.candidate.json",
    "lifecycle_protocol": "lifecycle_protocol.candidate.json",
    "analysis_plan": "analysis_plan.candidate.json",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--calibration-replay", type=Path, required=True)
    parser.add_argument("--binding-audit", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--evaluation-plan", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--pilot-plan-sha256", required=True)
    parser.add_argument("--pilot-campaign-index-sha256", required=True)
    parser.add_argument("--cost-upper-bound", type=Path, required=True)
    parser.add_argument("--approval-record", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    _require_sha256(args.protocol_sha256, "protocol-sha256")
    _require_sha256(args.pilot_plan_sha256, "pilot-plan-sha256")
    _require_sha256(args.pilot_campaign_index_sha256, "pilot-campaign-index-sha256")

    calibration = _load_json(args.calibration)
    replay = _load_json(args.calibration_replay)
    if not verify_calibration_candidate(calibration):
        raise SystemExit("calibration candidate hash is invalid")
    if calibration != replay:
        raise SystemExit("independent calibration replay differs from the reviewed candidate")
    binding_audit = _load_json(args.binding_audit)
    _verify_binding_audit(binding_audit, calibration=calibration)

    evaluation_plan = load_campaign_plan(args.evaluation_plan, require_frozen=False)
    if evaluation_plan.purpose != "formal_evaluation":
        raise SystemExit("evaluation-plan must be a formal_evaluation candidate")

    population_candidate = _load_json(args.population)
    candidate_payloads = {
        artifact_name: _load_json(args.candidate_dir / filename)
        for artifact_name, filename in PROMOTED_CANDIDATES.items()
    }
    cost_candidate = _load_json(args.cost_upper_bound)
    cost_blockers = verify_cost_upper_bound_candidate(
        cost_candidate,
        plan=evaluation_plan,
    )
    if cost_blockers:
        raise SystemExit("cost upper bound rejected: " + "; ".join(cost_blockers))
    approval_scope = {
        "evaluation_plan_sha256": evaluation_plan.plan_sha256,
        "protocol_implementation_sha256": args.protocol_sha256,
        "population_candidate_sha256": population_candidate.get("candidate_sha256"),
        "calibration_candidate_sha256": calibration["candidate_sha256"],
        "contract_binding_audit_sha256": binding_audit["audit_sha256"],
        "cost_upper_bound_candidate_sha256": cost_candidate["candidate_sha256"],
        "protocol_candidate_sha256s": {
            name: payload.get("candidate_sha256")
            for name, payload in sorted(candidate_payloads.items())
        },
    }
    approval_scope["approval_scope_sha256"] = canonical_sha256(approval_scope)
    approval_candidate = _load_json(args.approval_record)
    _verify_approval_record(
        approval_candidate,
        expected_scope=approval_scope,
    )

    governance = {
        "approval_record_candidate_sha256": approval_candidate["candidate_sha256"],
        "approval_scope": "protocol freeze and complete live formal campaign",
        "approval_scope_sha256": approval_scope["approval_scope_sha256"],
        "cost_upper_bound_candidate_sha256": cost_candidate["candidate_sha256"],
        "calibration_candidate_sha256": calibration["candidate_sha256"],
        "calibration_replay_exact": True,
        "contract_binding_audit_sha256": binding_audit["audit_sha256"],
        "pilot_plan_sha256": args.pilot_plan_sha256,
        "pilot_campaign_index_sha256": args.pilot_campaign_index_sha256,
        "protocol_implementation_sha256": args.protocol_sha256,
        "post_hoc_changes_forbidden": True,
    }

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit("atomic freeze output already exists; choose a new empty destination")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}

    population_violations = formal_population_violations(
        population_candidate,
        allowed_statuses={"pass", "ready_for_review"},
    )
    if population_violations:
        raise SystemExit(
            "population candidate violates the formal publication schema: "
            + "; ".join(population_violations[:20])
        )
    population = _promote_candidate(population_candidate, governance=governance)
    nested_validity = population.get("external_validity_requirements")
    if isinstance(nested_validity, dict):
        nested_validity["status"] = "frozen"
    population.pop("freeze_instruction", None)
    frozen_population_violations = formal_population_violations(
        population,
        allowed_statuses={"frozen"},
    )
    if frozen_population_violations:
        raise SystemExit(
            "promoted population violates the formal publication schema: "
            + "; ".join(frozen_population_violations[:20])
        )
    artifacts["population_manifest"] = seal_artifact(population)

    artifacts["contract_grid"] = seal_artifact(
        _build_contract_grid(
            calibration=calibration,
            evaluation_plan=evaluation_plan,
            governance=governance,
        )
    )

    for artifact_name, payload in candidate_payloads.items():
        artifacts[artifact_name] = seal_artifact(
            _promote_candidate(payload, governance=governance)
        )

    artifacts["cost_upper_bound"] = seal_artifact(
        _promote_candidate(cost_candidate, governance=governance)
    )
    artifacts["approval_record"] = seal_artifact(
        _promote_candidate(approval_candidate, governance=governance)
    )

    index = {
        "status": "frozen",
        "approval_record_sha256": artifacts["approval_record"]["artifact_sha256"],
        "cost_upper_bound_sha256": artifacts["cost_upper_bound"]["artifact_sha256"],
        "protocol_implementation_sha256": args.protocol_sha256,
        "calibration_candidate_sha256": calibration["candidate_sha256"],
        "contract_binding_audit_sha256": binding_audit["audit_sha256"],
        "artifacts": {
            name: payload["artifact_sha256"] for name, payload in sorted(artifacts.items())
        },
    }
    index["index_sha256"] = canonical_sha256(index)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        for artifact_name, payload in artifacts.items():
            (staging / f"{artifact_name}.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        (staging / "frozen_protocol_index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(index, sort_keys=True))
    return 0


def _verify_approval_record(
    payload: dict[str, Any], *, expected_scope: dict[str, Any]
) -> None:
    observed = payload.get("candidate_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    if observed != canonical_sha256(unsigned):
        raise SystemExit("approval record candidate hash is invalid")
    if payload.get("status") != "ready_for_review" or payload.get("decision") != "approved":
        raise SystemExit("approval record must contain an explicit approved decision")
    if not str(payload.get("approved_by") or "").strip():
        raise SystemExit("approval record must identify the approver")
    if not str(payload.get("approved_at_utc") or "").strip():
        raise SystemExit("approval record must record the approval time")
    if payload.get("approved_scope") != expected_scope:
        raise SystemExit("approval record does not cover the exact current-hash freeze scope")


def _verify_binding_audit(payload: dict[str, Any], *, calibration: dict[str, Any]) -> None:
    observed = payload.get("audit_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "audit_sha256"}
    if observed != canonical_sha256(unsigned):
        raise SystemExit("contract binding audit hash is invalid")
    if payload.get("status") != "pass" or payload.get("freeze_blockers"):
        raise SystemExit("contract binding audit did not pass")
    if payload.get("provenance_overlap"):
        raise SystemExit("contract binding audit overlaps calibration provenance")
    if payload.get("calibration_candidate_sha256") != calibration.get("candidate_sha256"):
        raise SystemExit("contract binding audit was produced for another calibration candidate")


def _build_contract_grid(
    *,
    calibration: dict[str, Any],
    evaluation_plan,
    governance: dict[str, Any],
) -> dict[str, Any]:
    contracts: dict[str, dict[str, set[int]]] = {}
    coverage_thresholds: set[float] = set()
    proposal_budgets: set[int] = set()
    execution_budgets: set[int] = set()
    for workload_plan in evaluation_plan.workloads:
        contract = workload_plan.workload.contract
        row = contracts.setdefault(
            contract.regime,
            {"system_counts": set(), "rhs_counts": set()},
        )
        row["system_counts"].add(int(contract.system_count))
        row["rhs_counts"].add(int(contract.rhs_count))
        coverage_thresholds.add(float(contract.coverage_threshold))
        proposal_budgets.add(int(contract.proposal_budget))
        execution_budgets.add(int(contract.trusted_execution_budget))

    # Register every arm-specific budget explicitly. Independent and seeded Q
    # search allocate their fixed schedule separately at each sequence position.
    if any(
        "RQ3_M" in item.research_questions for item in evaluation_plan.workloads
    ):
        m_budgets = {
            int(evaluation_plan.horizon),
            int(evaluation_plan.best_of_n_width),
            int(evaluation_plan.seeded_repair_protocol.proposals_per_unit),
        }
        proposal_budgets.update(m_budgets)
        execution_budgets.update(m_budgets)
    for item in evaluation_plan.workloads:
        if "RQ3_Q" not in item.research_questions:
            continue
        sequence_length = int(item.workload.contract.system_count)
        q_budgets = {
            sequence_length,
            sequence_length + int(evaluation_plan.horizon),
            sequence_length * int(evaluation_plan.best_of_n_width),
            sequence_length
            * int(evaluation_plan.seeded_repair_protocol.proposals_per_unit),
        }
        proposal_budgets.update(q_budgets)
        execution_budgets.update(q_budgets)

    return {
        "status": "frozen",
        "governance": governance,
        "calibration_rule": calibration["calibration_rule"],
        "target_tolerances": sorted(float(value) for value in calibration["target_tolerances"]),
        "coverage_thresholds": sorted(coverage_thresholds),
        "proposal_budgets": sorted(proposal_budgets),
        "trusted_execution_budgets": sorted(execution_budgets),
        "recommended_resource_conditions": calibration["recommended_resource_conditions"],
        "resource_measurement": (
            "peak RAM is the maximum measured RSS across the outer workload-arm worker "
            "and all per-action numerical workers"
        ),
        "timeout_measurement": "each legal numerical action is bounded in a fresh spawned worker",
        "contracts": [
            {
                "regime": regime,
                "system_counts": sorted(values["system_counts"]),
                "rhs_counts": sorted(values["rhs_counts"]),
            }
            for regime, values in sorted(contracts.items())
        ],
    }


def _promote_candidate(payload: dict[str, Any], *, governance: dict[str, Any]) -> dict[str, Any]:
    expected = payload.get("candidate_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    if not isinstance(expected, str) or expected != canonical_sha256(unsigned):
        raise SystemExit("source candidate hash is invalid")
    promoted = {
        key: value
        for key, value in unsigned.items()
        if key not in {"freeze_blocker", "freeze_blockers"}
    }
    promoted["status"] = "frozen"
    promoted["source_candidate_sha256"] = expected
    promoted["governance"] = governance
    return promoted


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise SystemExit(f"{name} must be a lowercase SHA-256 digest")


if __name__ == "__main__":
    raise SystemExit(main())

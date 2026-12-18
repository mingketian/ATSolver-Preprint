"""Prepare and atomically freeze exact final-native campaign plans.

This governance tool is intentionally outside the claim-bearing implementation
snapshot.  Review preparation and freezing are separate operations: ``prepare``
materializes plan-bound protocol and cost candidates, while ``freeze`` requires
an explicit, self-hashed approval over those exact candidates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agentic_solver.cli.build_formal_freeze_candidates import main as build_candidates
from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import (
    build_cost_upper_bound_candidate,
    verify_cost_upper_bound_candidate,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.plan_sealing import seal_campaign_plan
from agentic_solver.formal_protocol.advisor_population import (
    advisor_population_violations,
    is_advisor_population,
)
from agentic_solver.formal_protocol.population import formal_population_violations
from agentic_solver.formal_protocol.reporting import atomic_write_json


PROTOCOL_CANDIDATES = (
    "action_registry",
    "verifier_protocol",
    "arm_assignments",
    "lifecycle_protocol",
    "analysis_plan",
)

QUALIFIED_GOVERNANCE_ONLY_FILES = frozenset(
    {
        "src/agentic_solver/cli/estimate_formal_campaign_cost.py",
        "src/agentic_solver/cli/preflight_formal_campaign.py",
        "src/agentic_solver/formal_protocol/cost_estimator.py",
        "src/agentic_solver/formal_protocol/postflight.py",
        "src/agentic_solver/formal_protocol/preflight.py",
        "src/agentic_solver/formal_protocol/plan_sealing.py",
    }
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    _add_common_arguments(prepare)
    prepare.add_argument(
        "--assumed-input-tokens-per-provider-call", type=int, required=True
    )
    prepare.add_argument("--output-dir", type=Path, required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--review-dir", type=Path, required=True)
    freeze.add_argument("--approval-record", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _prepare(args)
    return _freeze(args)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--master-plan", type=Path, required=True)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--pilot-index", type=Path, required=True)
    parser.add_argument("--pilot-postflight", type=Path, required=True)
    parser.add_argument("--pilot-parent-snapshot", type=Path)
    parser.add_argument("--current-snapshot", type=Path)


def _prepare(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace existing review directory: {output_dir}")
    if args.assumed_input_tokens_per_provider_call < 1:
        raise SystemExit("input-token assumption must be positive")

    master = load_campaign_plan(args.master_plan, require_frozen=False)
    plan_paths = [path.resolve() for path in args.plan]
    plans = [load_campaign_plan(path, require_frozen=False) for path in plan_paths]
    _validate_source_plans(master=master, plans=plans)
    pilot_evidence = _validate_pilot_evidence(
        protocol_sha256=master.protocol_sha256,
        pilot_index_path=args.pilot_index,
        pilot_postflight_path=args.pilot_postflight,
        pilot_parent_snapshot_path=args.pilot_parent_snapshot,
        current_snapshot_path=args.current_snapshot,
    )
    population = _load_candidate(args.population)
    violations = formal_population_violations(
        population, allowed_statuses={"pass", "ready_for_review"}
    )
    if violations:
        raise ValueError("population candidate is invalid: " + "; ".join(violations[:20]))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        shutil.copy2(args.population, staging / "population_manifest.candidate.json")
        scopes: dict[str, Any] = {}
        for source_path, plan in zip(plan_paths, plans, strict=True):
            stem = source_path.name.removesuffix(".candidate.json")
            plan_dir = staging / stem
            plan_dir.mkdir()
            shutil.copy2(source_path, plan_dir / "campaign_plan.candidate.json")
            build_candidates(
                [
                    "--repo-root",
                    str(args.repo_root.resolve()),
                    "--output-dir",
                    str(plan_dir),
                    "--plan",
                    str(source_path),
                ]
            )
            cost = build_cost_upper_bound_candidate(
                plan,
                assumed_input_tokens_per_provider_call=(
                    args.assumed_input_tokens_per_provider_call
                ),
            )
            atomic_write_json(plan_dir / "cost_upper_bound.candidate.json", cost)
            protocol_hashes = {
                name: _load_candidate(plan_dir / f"{name}.candidate.json")[
                    "candidate_sha256"
                ]
                for name in PROTOCOL_CANDIDATES
            }
            scopes[plan.plan_id] = {
                "directory": stem,
                "plan_sha256": plan.plan_sha256,
                "protocol_sha256": plan.protocol_sha256,
                "cost_candidate_sha256": cost["candidate_sha256"],
                "provider_cost_upper_bound_usd": cost[
                    "provider_cost_upper_bound_usd"
                ],
                "protocol_candidate_sha256s": protocol_hashes,
            }

        review = {
            "schema_version": "atsolver-final-native-freeze-review-v2",
            "status": "ready_for_review",
            "protocol_sha256": master.protocol_sha256,
            "source_master_plan_sha256": master.plan_sha256,
            "population_candidate_sha256": population["candidate_sha256"],
            "pilot_evidence": pilot_evidence,
            "assumed_input_tokens_per_provider_call": (
                args.assumed_input_tokens_per_provider_call
            ),
            "plans": dict(sorted(scopes.items())),
            "total_provider_cost_upper_bound_usd": sum(
                float(scope["provider_cost_upper_bound_usd"])
                for scope in scopes.values()
            ),
            "approval_required": True,
            "post_hoc_changes_forbidden": True,
        }
        review["review_sha256"] = canonical_sha256(review)
        atomic_write_json(staging / "REVIEW_INDEX.json", review)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "plan_count": len(plans),
                "review_sha256": review["review_sha256"],
                "total_provider_cost_upper_bound_usd": review[
                    "total_provider_cost_upper_bound_usd"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


def _freeze(args: argparse.Namespace) -> int:
    review_dir = args.review_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace existing freeze directory: {output_dir}")
    review = _load_self_hashed(review_dir / "REVIEW_INDEX.json", "review_sha256")
    approval = _load_self_hashed(args.approval_record, "approval_sha256")
    _validate_approval(review=review, approval=approval)
    population_candidate = _load_candidate(
        review_dir / "population_manifest.candidate.json"
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    frozen_plans: dict[str, Any] = {}
    try:
        for plan_id, scope in sorted(review["plans"].items()):
            review_plan_dir = review_dir / scope["directory"]
            plan = load_campaign_plan(
                review_plan_dir / "campaign_plan.candidate.json",
                require_frozen=False,
            )
            cost_candidate = _load_candidate(
                review_plan_dir / "cost_upper_bound.candidate.json"
            )
            cost_blockers = verify_cost_upper_bound_candidate(
                cost_candidate, plan=plan
            )
            if cost_blockers:
                raise ValueError(
                    f"invalid cost candidate for {plan_id}: " + "; ".join(cost_blockers)
                )

            governance = {
                "approval_record_candidate_sha256": approval["approval_sha256"],
                "approval_scope_sha256": review["review_sha256"],
                "pilot_plan_sha256": review["pilot_evidence"]["pilot_plan_sha256"],
                "protocol_implementation_sha256": review["protocol_sha256"],
                "post_hoc_changes_forbidden": True,
            }
            artifacts = _build_frozen_artifacts(
                plan=plan,
                population_candidate=population_candidate,
                review_plan_dir=review_plan_dir,
                cost_candidate=cost_candidate,
                approval=approval,
                governance=governance,
            )
            target = staging / scope["directory"]
            target.mkdir()
            for name, payload in artifacts.items():
                atomic_write_json(target / f"{name}.json", payload)
            frozen_path = target / "campaign_plan.frozen.json"
            sealed = seal_campaign_plan(
                plan=plan,
                artifacts=artifacts,
                output_path=frozen_path,
            )
            atomic_write_json(frozen_path, sealed.model_dump(mode="json"))
            frozen_plans[plan_id] = {
                "path": f"{scope['directory']}/campaign_plan.frozen.json",
                "source_plan_sha256": plan.plan_sha256,
                "frozen_plan_sha256": sealed.plan_sha256,
                "provider_cost_upper_bound_usd": cost_candidate[
                    "provider_cost_upper_bound_usd"
                ],
            }

        index = {
            "schema_version": "atsolver-final-native-atomic-freeze-v2",
            "status": "frozen",
            "protocol_sha256": review["protocol_sha256"],
            "freeze_tool_sha256": _sha256_file(Path(__file__)),
            "source_master_plan_sha256": review["source_master_plan_sha256"],
            "review_sha256": review["review_sha256"],
            "approval_sha256": approval["approval_sha256"],
            "pilot_evidence": review["pilot_evidence"],
            "plans": dict(sorted(frozen_plans.items())),
            "post_hoc_changes_forbidden": True,
        }
        index["index_sha256"] = canonical_sha256(index)
        atomic_write_json(staging / "FROZEN_INDEX.json", index)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "status": "frozen",
                "plan_count": len(frozen_plans),
                "index_sha256": index["index_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


def _build_frozen_artifacts(
    *,
    plan: Any,
    population_candidate: dict[str, Any],
    review_plan_dir: Path,
    cost_candidate: dict[str, Any],
    approval: dict[str, Any],
    governance: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    artifacts = {
        "population_manifest": _promote_population_candidate(
            population_candidate, governance=governance
        ),
        "contract_grid": seal_artifact(_exact_contract_grid(plan, governance)),
    }
    for name in PROTOCOL_CANDIDATES:
        candidate = _load_candidate(review_plan_dir / f"{name}.candidate.json")
        artifacts[name] = seal_artifact(
            _promote_candidate(candidate, governance=governance)
        )
    artifacts["cost_upper_bound"] = seal_artifact(
        _promote_candidate(cost_candidate, governance=governance)
    )
    approval_artifact = {
        "schema_version": "atsolver-formal-plan-approval-v2",
        "status": "frozen",
        "source_candidate_sha256": approval["approval_sha256"],
        "decision": "approved",
        "approved_by": approval["approved_by"],
        "approved_at_utc": approval["approved_at_utc"],
        "approved_plan_sha256": plan.plan_sha256,
        "approved_protocol_sha256": plan.protocol_sha256,
        "approved_cost_candidate_sha256": cost_candidate["candidate_sha256"],
        "review_sha256": approval["review_sha256"],
        "governance": governance,
    }
    artifacts["approval_record"] = seal_artifact(approval_artifact)
    return artifacts


def _exact_contract_grid(plan: Any, governance: dict[str, Any]) -> dict[str, Any]:
    contracts: dict[str, dict[str, set[int]]] = {}
    resource_conditions: set[tuple[int, float]] = set()
    for item in plan.workloads:
        contract = item.workload.contract
        row = contracts.setdefault(
            contract.regime, {"system_counts": set(), "rhs_counts": set()}
        )
        row["system_counts"].add(int(contract.system_count))
        row["rhs_counts"].add(int(contract.rhs_count))
        resource_conditions.add(
            (
                int(contract.peak_memory_bytes or 0),
                float(contract.per_action_timeout_sec or 0.0),
            )
        )
    return {
        "status": "frozen",
        "governance": governance,
        "binding_rule": "exact prespecified contracts in the approved campaign plan",
        "incumbent_noise_margin_policy": "disabled_zero",
        "contracts": [
            {
                "regime": regime,
                "system_counts": sorted(values["system_counts"]),
                "rhs_counts": sorted(values["rhs_counts"]),
            }
            for regime, values in sorted(contracts.items())
        ],
        "target_tolerances": sorted(
            {float(item.workload.contract.target_tolerance) for item in plan.workloads}
        ),
        "coverage_thresholds": sorted(
            {float(item.workload.contract.coverage_threshold) for item in plan.workloads}
        ),
        "proposal_budgets": sorted(
            {int(item.workload.contract.proposal_budget) for item in plan.workloads}
        ),
        "trusted_execution_budgets": sorted(
            {
                int(item.workload.contract.trusted_execution_budget)
                for item in plan.workloads
            }
        ),
        "recommended_resource_conditions": [
            {"peak_memory_bytes": memory, "per_action_timeout_sec": timeout}
            for memory, timeout in sorted(resource_conditions)
        ],
    }


def _validate_source_plans(*, master: Any, plans: list[Any]) -> None:
    if master.status != "draft" or master.purpose != "formal_evaluation":
        raise ValueError("master plan must be a draft formal evaluation")
    master_contracts = _contract_bindings(master)
    for plan in plans:
        if plan.status != "draft" or plan.purpose != "formal_evaluation":
            raise ValueError(f"source plan is not a draft formal evaluation: {plan.plan_id}")
        if plan.protocol_sha256 != master.protocol_sha256:
            raise ValueError(f"implementation mismatch: {plan.plan_id}")
        if plan.evaluation_panel.get("incumbent_noise_margin_policy") != "disabled_zero":
            raise ValueError(f"nonzero or unspecified incumbent noise policy: {plan.plan_id}")
        if _contract_bindings(plan) != master_contracts:
            raise ValueError(f"workload contracts differ from master: {plan.plan_id}")


def _validate_pilot_evidence(
    *,
    protocol_sha256: str,
    pilot_index_path: Path,
    pilot_postflight_path: Path,
    pilot_parent_snapshot_path: Path | None,
    current_snapshot_path: Path | None,
) -> dict[str, Any]:
    pilot_index = _load_json(pilot_index_path)
    pilot_postflight = _load_json(pilot_postflight_path)
    if pilot_postflight.get("status") != "passed":
        raise ValueError("pilot postflight did not pass")
    pilot_protocol = pilot_postflight.get("protocol_sha256")
    if pilot_index.get("protocol_sha256") != pilot_protocol:
        raise ValueError("pilot index and postflight implementation hashes differ")
    governance_delta = None
    if pilot_protocol != protocol_sha256:
        governance_delta = _validate_governance_only_delta(
            pilot_protocol_sha256=str(pilot_protocol),
            current_protocol_sha256=protocol_sha256,
            pilot_parent_snapshot_path=pilot_parent_snapshot_path,
            current_snapshot_path=current_snapshot_path,
        )
    if pilot_index.get("plan_sha256") != pilot_postflight.get("plan_sha256"):
        raise ValueError("pilot index and postflight plan hashes differ")
    if pilot_index.get("integrity_violations"):
        raise ValueError("pilot index contains integrity violations")
    if pilot_index.get("api_key_recorded"):
        raise ValueError("pilot index records an API key")
    return {
        "pilot_plan_sha256": pilot_index["plan_sha256"],
        "pilot_index_file_sha256": _sha256_file(pilot_index_path),
        "pilot_postflight_file_sha256": _sha256_file(pilot_postflight_path),
        "pilot_postflight_checks": {
            "passed": pilot_postflight.get("checks_passed"),
            "total": pilot_postflight.get("checks_total"),
        },
        "governance_only_delta": governance_delta,
    }


def _validate_approval(*, review: dict[str, Any], approval: dict[str, Any]) -> None:
    required = {
        "status": "approved",
        "decision": "approved",
        "review_sha256": review["review_sha256"],
        "protocol_sha256": review["protocol_sha256"],
        "source_master_plan_sha256": review["source_master_plan_sha256"],
        "pilot_plan_sha256": review["pilot_evidence"]["pilot_plan_sha256"],
    }
    for key, expected in required.items():
        if approval.get(key) != expected:
            raise ValueError(f"approval record mismatch: {key}")
    if not str(approval.get("approved_by") or "").strip():
        raise ValueError("approval record does not identify the approver")
    if not str(approval.get("approved_at_utc") or "").strip():
        raise ValueError("approval record does not include an approval timestamp")
    if approval.get("approved_plan_scopes") != review["plans"]:
        raise ValueError("approval does not cover the exact reviewed plan scopes")
    if approval.get("post_hoc_changes_forbidden") is not True:
        raise ValueError("approval does not forbid post-hoc changes")


def _validate_governance_only_delta(
    *,
    pilot_protocol_sha256: str,
    current_protocol_sha256: str,
    pilot_parent_snapshot_path: Path | None,
    current_snapshot_path: Path | None,
) -> dict[str, Any]:
    if pilot_parent_snapshot_path is None or current_snapshot_path is None:
        raise ValueError(
            "implementation changed after pilot without both implementation snapshots"
        )
    parent = _load_json(pilot_parent_snapshot_path)
    current = _load_json(current_snapshot_path)
    if parent.get("snapshot_sha256") != pilot_protocol_sha256:
        raise ValueError("pilot parent snapshot does not match pilot implementation")
    if current.get("snapshot_sha256") != current_protocol_sha256:
        raise ValueError("current snapshot does not match master implementation")
    parent_files = {item["path"]: item["sha256"] for item in parent.get("files", [])}
    current_files = {item["path"]: item["sha256"] for item in current.get("files", [])}
    changed_files = sorted(
        path
        for path in parent_files.keys() | current_files.keys()
        if parent_files.get(path) != current_files.get(path)
    )
    if not changed_files or not set(changed_files) <= QUALIFIED_GOVERNANCE_ONLY_FILES:
        raise ValueError(
            "post-pilot implementation delta is not the reviewed governance-only patch"
        )
    return {
        "classification": "reviewed_governance_and_usage_accounting_only",
        "pilot_parent_protocol_sha256": pilot_protocol_sha256,
        "current_protocol_sha256": current_protocol_sha256,
        "changed_files": changed_files,
        "pilot_parent_snapshot_file_sha256": _sha256_file(
            pilot_parent_snapshot_path
        ),
        "current_snapshot_file_sha256": _sha256_file(current_snapshot_path),
        "policy_execution_verifier_native_semantics_changed": False,
    }


def _contract_bindings(plan: Any) -> dict[str, str]:
    return {
        item.workload.workload_id: canonical_sha256(
            item.workload.contract.model_dump(mode="json")
        )
        for item in plan.workloads
    }


def _promote_candidate(
    payload: dict[str, Any], *, governance: dict[str, Any]
) -> dict[str, Any]:
    expected = payload.get("candidate_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "candidate_sha256"}
    if not isinstance(expected, str) or expected != canonical_sha256(unsigned):
        raise ValueError("candidate artifact hash mismatch")
    promoted = copy.deepcopy({
        key: value
        for key, value in unsigned.items()
        if key not in {"freeze_blocker", "freeze_blockers"}
    })
    promoted.update(
        {
            "status": "frozen",
            "source_candidate_sha256": expected,
            "governance": governance,
        }
    )
    return promoted


def _promote_population_candidate(
    payload: dict[str, Any], *, governance: dict[str, Any]
) -> dict[str, Any]:
    if is_advisor_population(payload):
        candidate_violations = advisor_population_violations(
            payload, allowed_statuses={"candidate", "ready_for_review"}
        )
        if candidate_violations:
            raise ValueError(
                "advisor population candidate is invalid: "
                + "; ".join(candidate_violations[:20])
            )
        promoted = seal_artifact(_promote_candidate(payload, governance=governance))
        frozen_violations = advisor_population_violations(
            promoted, allowed_statuses={"frozen"}
        )
        if frozen_violations:
            raise ValueError(
                "frozen advisor population is invalid: "
                + "; ".join(frozen_violations[:20])
            )
        return promoted
    candidate_violations = formal_population_violations(
        payload, allowed_statuses={"pass", "ready_for_review"}
    )
    if candidate_violations:
        raise ValueError(
            "population candidate violates the publication schema: "
            + "; ".join(candidate_violations[:20])
        )
    promoted = _promote_candidate(payload, governance=governance)
    nested = promoted.get("external_validity_requirements")
    if isinstance(nested, dict):
        nested["status"] = "frozen"
    promoted.pop("freeze_instruction", None)
    frozen_violations = formal_population_violations(
        promoted, allowed_statuses={"frozen"}
    )
    if frozen_violations:
        raise ValueError(
            "frozen population violates the publication schema: "
            + "; ".join(frozen_violations[:20])
        )
    return seal_artifact(promoted)


def _load_candidate(path: Path) -> dict[str, Any]:
    return _load_self_hashed(path, "candidate_sha256")


def _load_self_hashed(path: Path, field: str) -> dict[str, Any]:
    payload = _load_json(path)
    observed = payload.get(field)
    unsigned = {key: value for key, value in payload.items() if key != field}
    if not isinstance(observed, str) or observed != canonical_sha256(unsigned):
        raise ValueError(f"invalid self hash: {path}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

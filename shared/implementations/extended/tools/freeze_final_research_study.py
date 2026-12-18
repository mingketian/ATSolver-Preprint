#!/usr/bin/env python3
"""Review and atomically freeze the runnable plans in a generated study spec.

This governance utility is deliberately outside the claim-bearing implementation
snapshot.  It freezes each non-Cartesian study job against its own population and
contract grid; it never promotes blocked RQ2, RQ3-M, or RQ4 templates before their
prespecified dependent artifacts exist.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_solver.cli.build_formal_freeze_candidates import main as build_candidates
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import (
    build_cost_upper_bound_candidate,
    verify_cost_upper_bound_candidate,
)
from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.plan_sealing import seal_campaign_plan
from agentic_solver.formal_protocol.population import (
    _connected_split_groups,
    _materialize_row,
    _split_leakage,
    formal_population_violations,
)
from agentic_solver.formal_protocol.protocol_artifacts import (
    build_plan_arm_assignments,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json

from freeze_final_native_study import (
    PROTOCOL_CANDIDATES,
    _build_frozen_artifacts,
    _load_candidate,
    _sha256_file,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--repo-root", type=Path, default=Path.cwd())
    prepare.add_argument("--study-spec", type=Path, required=True)
    prepare.add_argument("--host-results-root", type=Path, required=True)
    prepare.add_argument("--runtime-results-root", type=Path, default=Path("/results"))
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument(
        "--assumed-input-tokens-per-provider-call", type=int, required=True
    )
    prepare.add_argument("--release-audit", type=Path, action="append", default=[])
    prepare.add_argument(
        "--include-job",
        action="append",
        default=[],
        help="freeze only these job IDs; by default every currently unblocked job",
    )
    prepare.add_argument(
        "--exclude-stage",
        action="append",
        default=[],
        help="leave jobs from this stage unresolved in the frozen study spec",
    )

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--review-dir", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument(
        "--runtime-output-dir",
        type=Path,
        required=True,
        help="path at which --output-dir is mounted in the formal runtime",
    )
    freeze.add_argument("--approved-by", required=True)
    freeze.add_argument(
        "--approval-basis",
        required=True,
        help="truthful description of the explicit human authorization",
    )

    args = parser.parse_args(argv)
    return _prepare(args) if args.command == "prepare" else _freeze(args)


def _prepare(args: argparse.Namespace) -> int:
    if args.assumed_input_tokens_per_provider_call < 1:
        raise SystemExit("input-token assumption must be positive")
    repo_root = args.repo_root.resolve()
    host_results_root = args.host_results_root.resolve()
    runtime_results_root = args.runtime_results_root
    spec = load_final_study_spec(args.study_spec.resolve())
    selected_ids = set(args.include_job)
    unknown = selected_ids - {job.job_id for job in spec.jobs}
    if unknown:
        raise SystemExit(f"unknown study jobs: {sorted(unknown)}")
    selected = [
        job
        for job in spec.jobs
        if job.blocked_reason is None
        and job.candidate_plan is not None
        and (not selected_ids or job.job_id in selected_ids)
        and job.stage not in set(args.exclude_stage)
    ]
    if not selected:
        raise SystemExit("no currently runnable candidate jobs were selected")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise SystemExit(f"refusing to replace review directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    scopes: dict[str, Any] = {}
    protocol_hashes: set[str] = set()
    try:
        for job in selected:
            plan_path = _host_path(
                job.candidate_plan,
                host_results_root=host_results_root,
                runtime_results_root=runtime_results_root,
            )
            population_path = _host_path(
                job.population_manifest,
                host_results_root=host_results_root,
                runtime_results_root=runtime_results_root,
            )
            plan = load_campaign_plan(plan_path, require_frozen=False)
            population = _load_or_materialize_population_candidate(
                population_path,
                plan=plan,
                repo_root=repo_root,
            )
            protocol_hashes.add(plan.protocol_sha256)
            plan_dir = staging / "jobs" / job.job_id
            plan_dir.mkdir(parents=True)
            shutil.copy2(plan_path, plan_dir / "campaign_plan.candidate.json")
            atomic_write_json(
                plan_dir / "population_manifest.candidate.json", population
            )
            dependent_artifacts = _copy_bound_plan_inputs(
                plan=plan,
                plan_path=plan_path,
                destination=plan_dir,
            )
            if "source_selection_artifact_sha256" in population:
                shutil.copy2(
                    population_path,
                    plan_dir / "population_selection_source.json",
                )
            execution_platforms = {
                item.workload.contract.execution_platform for item in plan.workloads
            }
            candidate_args = [
                "--repo-root",
                str(repo_root),
                "--output-dir",
                str(plan_dir),
            ]
            if execution_platforms == {"autopcg_native_v1"}:
                candidate_args.extend(["--plan", str(plan_path)])
                registry_mode = "plan_bound_native"
            elif execution_platforms == {"scipy_legacy_v1"}:
                registry_mode = "legacy_compatibility"
            else:
                raise ValueError(
                    f"unsupported mixed execution platforms for {job.job_id}: "
                    f"{sorted(execution_platforms)}"
                )
            build_candidates(candidate_args)
            if registry_mode == "legacy_compatibility":
                action_candidate = _load_candidate(
                    plan_dir / "action_registry.candidate.json"
                )
                lifecycle_candidate = _load_candidate(
                    plan_dir / "lifecycle_protocol.candidate.json"
                )
                assignments = build_plan_arm_assignments(
                    plan,
                    action_authority_sha256=action_candidate["candidate_sha256"],
                    trusted_runtime_sha256=lifecycle_candidate[
                        "candidate_sha256"
                    ],
                )
                assignment_candidate = {
                    "status": "ready_for_review",
                    **assignments,
                    "freeze_blockers": [
                        "review exact legacy compatibility arms and budgets"
                    ],
                }
                assignment_candidate["candidate_sha256"] = canonical_sha256(
                    assignment_candidate
                )
                atomic_write_json(
                    plan_dir / "arm_assignments.candidate.json",
                    assignment_candidate,
                )
            cost = build_cost_upper_bound_candidate(
                plan,
                assumed_input_tokens_per_provider_call=(
                    args.assumed_input_tokens_per_provider_call
                ),
            )
            atomic_write_json(plan_dir / "cost_upper_bound.candidate.json", cost)
            scopes[job.job_id] = {
                "job_id": job.job_id,
                "plan_id": plan.plan_id,
                "directory": f"jobs/{job.job_id}",
                "source_plan_sha256": plan.plan_sha256,
                "protocol_sha256": plan.protocol_sha256,
                "execution_platforms": sorted(execution_platforms),
                "action_registry_mode": registry_mode,
                "population_candidate_sha256": population["candidate_sha256"],
                "population_source_file_sha256": _sha256_file(population_path),
                "cost_candidate_sha256": cost["candidate_sha256"],
                "provider_cost_upper_bound_usd": cost[
                    "provider_cost_upper_bound_usd"
                ],
                "assigned_upper_bounds": cost["assigned_upper_bounds"],
                "dependent_artifacts": dependent_artifacts,
                "protocol_candidate_sha256s": {
                    name: _load_candidate(plan_dir / f"{name}.candidate.json")[
                        "candidate_sha256"
                    ]
                    for name in PROTOCOL_CANDIDATES
                },
            }
        if len(protocol_hashes) != 1:
            raise ValueError(
                f"selected plans do not share one implementation hash: {sorted(protocol_hashes)}"
            )
        release_audits = [
            _validated_release_audit(path.resolve()) for path in args.release_audit
        ]
        review = {
            "schema_version": "atsolver-final-research-study-review-v1",
            "status": "ready_for_human_approval",
            "study_id": spec.study_id,
            "source_study_spec_file_sha256": _sha256_file(args.study_spec.resolve()),
            "protocol_sha256": next(iter(protocol_hashes)),
            "assumed_input_tokens_per_provider_call": (
                args.assumed_input_tokens_per_provider_call
            ),
            "release_audits": release_audits,
            "pilot_required": False,
            "pilot_omission_reason": (
                "explicit study decision: execute the frozen full experiment directly; "
                "release tests, benchmark audit, native receipts, and formal preflight remain mandatory"
            ),
            "jobs": dict(sorted(scopes.items())),
            "total_provider_cost_upper_bound_usd": sum(
                float(scope["provider_cost_upper_bound_usd"])
                for scope in scopes.values()
            ),
            "post_hoc_changes_forbidden": True,
        }
        review["review_sha256"] = canonical_sha256(review)
        shutil.copy2(args.study_spec.resolve(), staging / "SOURCE_STUDY_SPEC.json")
        atomic_write_json(staging / "REVIEW_INDEX.json", review)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "job_count": len(scopes),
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
        raise SystemExit(f"refusing to replace freeze directory: {output_dir}")
    review = _load_self_hashed(review_dir / "REVIEW_INDEX.json", "review_sha256")
    source_spec_path = review_dir / "SOURCE_STUDY_SPEC.json"
    if _sha256_file(source_spec_path) != review["source_study_spec_file_sha256"]:
        raise ValueError("source study spec changed after review")
    source_spec = load_final_study_spec(source_spec_path)
    approved_at = datetime.now(timezone.utc).isoformat()
    approval = {
        "schema_version": "atsolver-final-research-study-approval-v1",
        "status": "approved",
        "decision": "approved",
        "review_sha256": review["review_sha256"],
        "protocol_sha256": review["protocol_sha256"],
        "approved_jobs": review["jobs"],
        "approved_total_provider_cost_upper_bound_usd": review[
            "total_provider_cost_upper_bound_usd"
        ],
        "approved_by": args.approved_by,
        "approved_at_utc": approved_at,
        "approval_basis": args.approval_basis,
        "post_hoc_changes_forbidden": True,
    }
    approval["approval_sha256"] = canonical_sha256(approval)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    frozen_jobs: dict[str, Any] = {}
    try:
        atomic_write_json(staging / "APPROVAL_RECORD.json", approval)
        for job_id, scope in sorted(review["jobs"].items()):
            source = review_dir / scope["directory"]
            plan = load_campaign_plan(
                source / "campaign_plan.candidate.json", require_frozen=False
            )
            population = _load_candidate(
                source / "population_manifest.candidate.json"
            )
            cost = _load_candidate(source / "cost_upper_bound.candidate.json")
            blockers = verify_cost_upper_bound_candidate(cost, plan=plan)
            if blockers:
                raise ValueError(
                    f"invalid cost candidate for {job_id}: " + ";".join(blockers)
                )
            governance = {
                "approval_record_candidate_sha256": approval["approval_sha256"],
                "approval_scope_sha256": review["review_sha256"],
                "protocol_implementation_sha256": review["protocol_sha256"],
                "pilot_required": False,
                "release_audits": review["release_audits"],
                "post_hoc_changes_forbidden": True,
            }
            per_plan_approval = {
                **approval,
                "approved_plan_sha256": plan.plan_sha256,
                "approved_protocol_sha256": plan.protocol_sha256,
                "approved_cost_candidate_sha256": cost["candidate_sha256"],
            }
            artifacts = _build_frozen_artifacts(
                plan=plan,
                population_candidate=population,
                review_plan_dir=source,
                cost_candidate=cost,
                approval=per_plan_approval,
                governance=governance,
            )
            target = staging / "jobs" / job_id
            target.mkdir(parents=True)
            for name, payload in artifacts.items():
                atomic_write_json(target / f"{name}.json", payload)
            dependent_paths = _promote_bound_plan_inputs(
                source=source,
                destination=target,
                declared=dict(scope.get("dependent_artifacts") or {}),
            )
            frozen_path = target / "campaign_plan.frozen.json"
            sealed = seal_campaign_plan(
                plan=plan,
                artifacts=artifacts,
                output_path=frozen_path,
                rq4_corpus_path=dependent_paths.get("retrieval_corpus_path"),
                f2_placebo_bank_path=dependent_paths.get("f2_placebo_bank_path"),
                rq3_m_control_bundle_path=dependent_paths.get(
                    "rq3_m_control_bundle_path"
                ),
            )
            atomic_write_json(frozen_path, sealed.model_dump(mode="json"))
            frozen_jobs[job_id] = {
                "path": f"jobs/{job_id}/campaign_plan.frozen.json",
                "source_plan_sha256": plan.plan_sha256,
                "frozen_plan_sha256": sealed.plan_sha256,
                "provider_cost_upper_bound_usd": cost[
                    "provider_cost_upper_bound_usd"
                ],
            }
        index = {
            "schema_version": "atsolver-final-research-study-freeze-v1",
            "status": "frozen",
            "review_sha256": review["review_sha256"],
            "approval_sha256": approval["approval_sha256"],
            "protocol_sha256": review["protocol_sha256"],
            "freeze_tool_sha256": _sha256_file(Path(__file__)),
            "jobs": dict(sorted(frozen_jobs.items())),
            "post_hoc_changes_forbidden": True,
        }
        index["index_sha256"] = canonical_sha256(index)
        atomic_write_json(staging / "FROZEN_INDEX.json", index)
        frozen_spec = _frozen_study_spec(
            source_spec=source_spec,
            frozen_jobs=frozen_jobs,
            runtime_output_dir=args.runtime_output_dir,
        )
        atomic_write_json(
            staging / "STUDY_SPEC.frozen.json",
            frozen_spec.model_dump(mode="json"),
        )
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "status": "frozen",
                "job_count": len(frozen_jobs),
                "index_sha256": index["index_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


def _frozen_study_spec(
    *,
    source_spec: FinalStudySpec,
    frozen_jobs: dict[str, Any],
    runtime_output_dir: Path,
) -> FinalStudySpec:
    payload = source_spec.model_dump(mode="json")
    payload["spec_role"] = "generated_execution_spec"
    for job in payload["jobs"]:
        frozen = frozen_jobs.get(job["job_id"])
        if frozen is None:
            continue
        job["frozen_plan"] = str(
            runtime_output_dir
            / "jobs"
            / job["job_id"]
            / "campaign_plan.frozen.json"
        )
        job["population_manifest"] = str(
            runtime_output_dir
            / "jobs"
            / job["job_id"]
            / "population_manifest.json"
        )
    return FinalStudySpec.model_validate(payload)


def _host_path(
    value: str,
    *,
    host_results_root: Path,
    runtime_results_root: Path,
) -> Path:
    path = Path(value)
    try:
        relative = path.relative_to(runtime_results_root)
    except ValueError:
        return path.resolve()
    return (host_results_root / relative).resolve()


_BOUND_PLAN_INPUTS = {
    "retrieval_corpus_path": "retrieval_corpus.bound.json",
    "f2_placebo_bank_path": "f2_placebo_bank.bound.json",
    "rq3_m_control_bundle_path": "rq3_m_control_bundle.bound.json",
}


def _copy_bound_plan_inputs(
    *, plan: Any, plan_path: Path, destination: Path
) -> dict[str, dict[str, str]]:
    """Copy candidate-relative dependent evidence into the immutable review."""

    copied: dict[str, dict[str, str]] = {}
    for field in _required_bound_plan_inputs(plan):
        filename = _BOUND_PLAN_INPUTS[field]
        value = getattr(plan, field)
        if not value:
            raise ValueError(f"required bound plan input is unset: {field}")
        source = Path(value)
        if not source.is_absolute():
            source = plan_path.resolve().parent / source
        source = source.resolve()
        if not source.is_file():
            raise ValueError(f"bound plan input is missing for {field}: {source}")
        target = destination / filename
        shutil.copy2(source, target)
        copied[field] = {
            "filename": filename,
            "source_file_sha256": _sha256_file(source),
        }
    return copied


def _required_bound_plan_inputs(plan: Any) -> set[str]:
    questions = {
        question
        for item in plan.workloads
        for question in item.research_questions
    }
    fields: set[str] = set()
    if (
        "RQ4" in questions
        or plan.evaluation_panel.get("comparison_protocol")
        == "c4_retrieval_channels_v1"
    ):
        fields.add("retrieval_corpus_path")
    if "RQ2_F2" in questions:
        fields.add("f2_placebo_bank_path")
    active_m = set(
        dict(plan.evaluation_panel.get("active_agent_arms") or {}).get("RQ3_M")
        or []
    )
    if active_m & {
        "frozen_expert_break_even",
        "supervised_ranker",
        "model_based_search",
    }:
        fields.add("rq3_m_control_bundle_path")
    return fields


def _promote_bound_plan_inputs(
    *,
    source: Path,
    destination: Path,
    declared: dict[str, Any],
) -> dict[str, Path]:
    """Verify reviewed bytes and place them beside the frozen plan."""

    promoted: dict[str, Path] = {}
    unknown = sorted(set(declared) - set(_BOUND_PLAN_INPUTS))
    if unknown:
        raise ValueError(f"unknown bound plan input fields: {unknown}")
    for field, metadata in declared.items():
        filename = str(metadata.get("filename") or "")
        if filename != _BOUND_PLAN_INPUTS[field]:
            raise ValueError(f"bound plan input filename drift: {field}")
        reviewed = source / filename
        expected = str(metadata.get("source_file_sha256") or "")
        if not reviewed.is_file() or _sha256_file(reviewed) != expected:
            raise ValueError(f"reviewed bound plan input changed: {field}")
        target = destination / filename
        shutil.copy2(reviewed, target)
        promoted[field] = target
    return promoted


def _load_or_materialize_population_candidate(
    path: Path,
    *,
    plan: Any,
    repo_root: Path,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidate_sha256 = payload.get("candidate_sha256")
    if isinstance(candidate_sha256, str):
        return _load_candidate(path)

    artifact_sha256 = payload.get("artifact_sha256")
    unsigned = {
        key: value for key, value in payload.items() if key != "artifact_sha256"
    }
    if (
        payload.get("status") != "frozen"
        or not isinstance(artifact_sha256, str)
        or artifact_sha256 != canonical_sha256(unsigned)
    ):
        raise ValueError(f"population is neither a candidate nor a sealed selector: {path}")

    selected = {
        (
            str(row["benchmark_spec_sha256"]),
            int(row["rhs_count"]),
            str(row["workload_id"]),
        )
        for row in payload.get("rows", [])
    }
    observed = {
        (
            str(item.workload.provenance_sha256s[0]),
            int(item.workload.contract.rhs_count),
            str(item.workload.workload_id),
        )
        for item in plan.workloads
    }
    if observed != selected:
        raise ValueError(
            "campaign workloads do not exactly match the frozen population selector"
        )

    specs = {}
    for item in plan.workloads:
        if len(item.workload.case_specs) != 1:
            raise ValueError("selector materialization requires one case spec per workload")
        spec = item.workload.case_specs[0]
        provenance = str(item.workload.provenance_sha256s[0])
        if canonical_sha256(spec.model_dump(mode="json")) != provenance:
            raise ValueError(f"benchmark spec hash mismatch: {provenance}")
        specs[provenance] = spec

    rows = [
        _materialize_row(spec=specs[provenance], repo_root=repo_root)
        for provenance in sorted(specs)
    ]
    split = str(plan.evaluation_panel.get("source_split") or "development")
    for row in rows:
        row["split"] = split
        row["source_alias_ids"] = []
        row["canonical_descriptor_ids"] = []
    split_groups = _connected_split_groups(rows)
    for index, row in enumerate(rows):
        row["split_group"] = split_groups[index]
    leakage = _split_leakage(rows, key="matrix_sha256") + _split_leakage(
        rows, key="family_group"
    )
    if leakage:
        raise ValueError(f"materialized selector population leaks across splits: {leakage[:5]}")

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[str(row["matrix_sha256"])].append(str(row["workload_id"]))
    candidate = {
        "schema_version": "atsolver-plan-population-from-frozen-selector-v1",
        "status": "ready_for_review",
        "case_count": len(rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "family_group_count": len({str(row["family_group"]) for row in rows}),
        "split_group_count": len(set(split_groups.values())),
        "rows": rows,
        "duplicate_matrix_groups": [
            sorted(ids) for ids in matrix_groups.values() if len(ids) > 1
        ],
        "split_leakage": [],
        "selection_rule": str(payload.get("selection_rule") or ""),
        "source_selection_artifact_sha256": artifact_sha256,
        "source_selection_file_sha256": _sha256_file(path),
        "selected_campaign_workload_count": len(selected),
    }
    candidate["candidate_sha256"] = canonical_sha256(candidate)
    violations = formal_population_violations(
        candidate, allowed_statuses={"ready_for_review"}
    )
    if violations:
        raise ValueError(
            "materialized selector population is invalid: "
            + "; ".join(violations[:20])
        )
    return candidate


def _load_self_hashed(path: Path, field: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.get(field)
    unsigned = {key: value for key, value in payload.items() if key != field}
    if not isinstance(expected, str) or expected != canonical_sha256(unsigned):
        raise ValueError(f"self hash mismatch: {path}")
    return payload


def _validated_release_audit(path: Path) -> dict[str, str]:
    """Reject a failed or unsealed audit before it can enter an approval."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"release audit is unreadable: {path}") from exc
    status = str(payload.get("status") or "")
    if status not in {
        "pass",
        "matches_prespecified_levels",
        "formal_host_route_map_ready",
    }:
        raise ValueError(f"release audit did not pass: {path}:{status}")
    hash_fields = [
        field
        for field in ("audit_sha256", "artifact_sha256")
        if field in payload
    ]
    if len(hash_fields) != 1:
        raise ValueError(f"release audit must contain one recognized self hash: {path}")
    field = hash_fields[0]
    expected = payload[field]
    unsigned = {key: value for key, value in payload.items() if key != field}
    if not isinstance(expected, str) or expected != canonical_sha256(unsigned):
        raise ValueError(f"release audit self hash mismatch: {path}")
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "schema_version": str(payload.get("schema_version") or ""),
        "status": status,
        "self_hash_field": field,
        "self_hash": expected,
    }


if __name__ == "__main__":
    raise SystemExit(main())

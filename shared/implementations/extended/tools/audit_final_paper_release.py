#!/usr/bin/env python3
"""Fail-closed audit for the finalized advisor-matrix paper artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import load_final_study_spec
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import formal_population_identity_sha256
from agentic_solver.cli.snapshot_formal_implementation import (
    current_implementation_snapshot,
)


EXPECTED_DOCS = tuple(f"{index:02d}_" for index in range(1, 8))
SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"sk-[0-9A-Za-z_-]{20,}"),
)
MACHINE_PATH_PATTERNS = (
    re.compile(r"/Users/[^/\s]+/"),
    re.compile(r"/home/[^/\s]+/"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+\\"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _secret_findings(text: str) -> list[str]:
    return [pattern.pattern for pattern in SECRET_PATTERNS if pattern.search(text)]


def _machine_path_findings(text: str) -> list[str]:
    return [pattern.pattern for pattern in MACHINE_PATH_PATTERNS if pattern.search(text)]


def _verify_primary_package(primary_root: Path) -> list[str]:
    blockers: list[str] = []
    if not (primary_root / "PRIMARY_REPORT_INDEX.json").is_file() and (
        primary_root / "primary/PRIMARY_REPORT_INDEX.json"
    ).is_file():
        primary_root = primary_root / "primary"
    path = primary_root / "PRIMARY_REPORT_INDEX.json"
    if not path.is_file():
        return ["primary_report_index_missing"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-primary-report-index-v2":
        blockers.append("primary_report_schema_mismatch")
    observed = payload.get("report_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "report_sha256"}
    if observed != canonical_sha256(unsigned):
        blockers.append("primary_report_hash_mismatch")
    for relative, expected in dict(payload.get("artifact_sha256s") or {}).items():
        candidate = Path(str(relative))
        if candidate.is_absolute():
            blockers.append(f"primary_artifact_path_absolute:{relative}")
            continue
        artifact = primary_root / candidate
        if not artifact.is_file():
            blockers.append(f"primary_artifact_missing:{relative}")
        elif _sha256(artifact) != expected:
            blockers.append(f"primary_artifact_hash_mismatch:{relative}")
    for job in payload.get("jobs") or []:
        for field in ("summary", "effect_sizes", "claim_matrix", "latex_table"):
            if Path(str(job.get(field) or "")).is_absolute():
                blockers.append(f"primary_job_path_absolute:{job.get('job_id')}:{field}")
        for field in ("ledgers", "figures"):
            if any(Path(str(item)).is_absolute() for item in job.get(field) or []):
                blockers.append(f"primary_job_path_absolute:{job.get('job_id')}:{field}")
    return blockers


def audit_release(
    *,
    repo_root: Path,
    study_root: Path,
    primary_report: Path | None = None,
    result_root: Path | None = None,
) -> dict[str, Any]:
    root = repo_root.resolve()
    study = study_root.resolve()
    blockers: list[str] = []
    notes: list[str] = []

    spec_path = study / "STUDY_SPEC.json"
    preparation_path = study / "PREPARATION_INDEX.json"
    spec = load_final_study_spec(spec_path)
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    observed_preparation_hash = preparation.get("preparation_sha256")
    unsigned_preparation = {
        key: value
        for key, value in preparation.items()
        if key != "preparation_sha256"
    }
    if observed_preparation_hash != canonical_sha256(unsigned_preparation):
        blockers.append("preparation_index_hash_mismatch")
    if len(spec.jobs) != 28 or preparation.get("job_count") != 28:
        blockers.append("final_job_count_not_28")
    if preparation.get("provider_repetition_labels") != [0, 1, 2]:
        blockers.append("provider_repetition_labels_not_0_1_2")

    population_counts = {}
    for label, expected in (("research", 35), ("development", 7)):
        relative = preparation.get(f"{label}_population")
        if not isinstance(relative, str):
            blockers.append(f"{label}_population_path_missing")
            continue
        path = root / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        try:
            formal_population_identity_sha256(payload)
        except ValueError as exc:
            blockers.append(f"{label}_population_invalid:{exc}")
        population_counts[label] = payload.get("case_count")
        if payload.get("case_count") != expected:
            blockers.append(f"{label}_population_count_not_{expected}")

    expected_plan_hashes = dict(preparation.get("plan_sha256s") or {})
    implementation_hashes = set()
    providers = set()
    models = set()
    observed_plan_hashes = {}
    for job in spec.jobs:
        if job.candidate_plan is None:
            blockers.append(f"candidate_plan_missing:{job.job_id}")
            continue
        plan = load_campaign_plan(root / job.candidate_plan, require_frozen=False)
        observed_plan_hashes[job.job_id] = plan.plan_sha256
        implementation_hashes.add(plan.protocol_sha256)
        providers.add(plan.provider.provider)
        models.add(plan.provider.model_id)
        if expected_plan_hashes.get(job.job_id) != plan.plan_sha256:
            blockers.append(f"plan_hash_mismatch:{job.job_id}")
    if set(expected_plan_hashes) != {job.job_id for job in spec.jobs}:
        blockers.append("preparation_plan_job_set_mismatch")
    if implementation_hashes != {preparation.get("implementation_sha256")}:
        blockers.append("plans_do_not_share_prepared_implementation_hash")
    current_implementation = current_implementation_snapshot()["snapshot_sha256"]
    if preparation.get("implementation_sha256") != current_implementation:
        blockers.append("prepared_implementation_does_not_match_current_code")
    if providers != {"openai"}:
        blockers.append(f"final_plan_provider_set_not_openai:{sorted(providers)}")
    if models != {"gpt-5.6-terra"}:
        blockers.append(f"final_plan_model_set_mismatch:{sorted(models)}")

    docs = sorted((study / "docs").glob("*.md"))
    doc_names = {path.name for path in docs}
    for prefix in EXPECTED_DOCS:
        if not any(name.startswith(prefix) for name in doc_names):
            blockers.append(f"appendix_record_missing:{prefix}")

    public_files = [
        path
        for path in study.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".md", ".csv", ".txt"}
    ]
    for path in public_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if _secret_findings(text):
            blockers.append(f"possible_secret_value:{path.relative_to(root)}")
        if _machine_path_findings(text):
            blockers.append(f"machine_local_path:{path.relative_to(root)}")

    if primary_report is not None:
        blockers.extend(_verify_primary_package(primary_report.resolve()))
    else:
        notes.append("primary_report_not_supplied_candidate_only_audit")

    completed_job_count = None
    if result_root is not None:
        completed_job_count = sum(
            (result_root / job.job_id / "STUDY_JOB_COMPLETE.json").is_file()
            for job in spec.jobs
        )
        if completed_job_count != len(spec.jobs):
            blockers.append(
                f"completed_job_count_mismatch:{completed_job_count}!={len(spec.jobs)}"
            )
        for job in spec.jobs:
            if not job.required_for_primary_claim:
                continue
            postflight = result_root / job.job_id / "POSTFLIGHT_AUDIT.json"
            if not postflight.is_file():
                blockers.append(f"primary_postflight_missing:{job.job_id}")

    payload = {
        "schema_version": "atsolver-final-paper-release-audit-v1",
        "status": "pass" if not blockers else "blocked",
        "study_id": spec.study_id,
        "job_count": len(spec.jobs),
        "population_counts": population_counts,
        "provider_set": sorted(providers),
        "model_set": sorted(models),
        "implementation_sha256s": sorted(implementation_hashes),
        "current_implementation_sha256": current_implementation,
        "observed_plan_sha256s": dict(sorted(observed_plan_hashes.items())),
        "completed_job_count": completed_job_count,
        "primary_report_checked": primary_report is not None,
        "blockers": sorted(set(blockers)),
        "notes": notes,
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--study-root",
        type=Path,
        default=Path("study/four_contributions_v3"),
    )
    parser.add_argument("--primary-report", type=Path)
    parser.add_argument("--result-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = audit_release(
        repo_root=args.repo_root,
        study_root=args.study_root,
        primary_report=args.primary_report,
        result_root=args.result_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": payload["status"], "output": str(args.output)}))
    return 0 if payload["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

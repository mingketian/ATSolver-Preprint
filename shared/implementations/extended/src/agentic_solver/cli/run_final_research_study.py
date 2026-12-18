"""Status, execute, and report the complete hash-bound ATSolver research study."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from agentic_solver.cli.run_formal_campaign import PROVIDER_KEY_READERS
from agentic_solver.formal_protocol.arm_selection import plan_requires_live_provider
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.final_study import (
    FinalStudyJob,
    FinalStudySpec,
    load_final_study_spec,
    paper_execution_jobs,
    resolve_job_paths,
    study_status,
)
from agentic_solver.formal_protocol.reporting import atomic_write_json


_STUDY_ARTIFACT_SENTINELS = {
    "campaigns": "formal_campaign_index.json",
    "aggregate": "formal_evaluation_summary.json",
    "evidence": "evidence_bundle_manifest.json",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path("study/four_contributions_v3/STUDY_SPEC.json"),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--output", type=Path)

    preflight_parser = subparsers.add_parser("preflight")
    _add_job_arguments(preflight_parser, output_required=False)
    preflight_parser.add_argument("--allow-missing-live-key", action="store_true")

    run_parser = subparsers.add_parser("run-job")
    _add_job_arguments(run_parser, output_required=True)
    run_parser.add_argument("--resume", action="store_true")

    stage_parser = subparsers.add_parser("run-stage")
    stage_parser.add_argument("--stage", required=True)
    stage_parser.add_argument("--output-root", type=Path, required=True)
    stage_parser.add_argument("--resume", action="store_true")

    ready_parser = subparsers.add_parser("run-ready")
    ready_parser.add_argument("--output-root", type=Path, required=True)
    ready_parser.add_argument("--resume", action="store_true")

    all_parser = subparsers.add_parser(
        "run-all",
        help=(
            "run the complete paper study in strict order; stop at a derived-asset "
            "checkpoint rather than skipping ahead"
        ),
    )
    all_parser.add_argument("--output-root", type=Path, required=True)
    all_parser.add_argument("--report-dir", type=Path, required=True)
    all_parser.add_argument("--resume", action="store_true")
    all_parser.add_argument("--exclude-compatibility", action="store_true")

    report_parser = subparsers.add_parser("report-core")
    report_parser.add_argument("--result-root", type=Path, required=True)
    report_parser.add_argument("--output-dir", type=Path, required=True)

    primary_report_parser = subparsers.add_parser("report-primary")
    primary_report_parser.add_argument("--result-root", type=Path, required=True)
    primary_report_parser.add_argument("--output-dir", type=Path, required=True)

    study_report_parser = subparsers.add_parser("report-study")
    study_report_parser.add_argument("--result-root", type=Path, required=True)
    study_report_parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[3]
    spec_path = (
        args.spec.resolve()
        if args.spec.is_absolute()
        else (repo_root / args.spec).resolve()
    )
    spec = load_final_study_spec(spec_path)

    if args.command == "status":
        payload = study_status(spec=spec, repo_root=repo_root)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if spec.spec_role != "generated_execution_spec":
        parser.error(
            "the checked-in STUDY_SPEC.json is a generation blueprint; run "
            "scripts/prepare_finalized_paper_study.py, review/freeze its "
            "currently unblocked jobs, and pass STUDY_SPEC.frozen.json (or a "
            "later dependent-asset successor) with --spec"
        )
    if args.command == "preflight":
        job = spec.job(args.job)
        plan, population = _job_paths(args, job, repo_root)
        output = args.output or Path("PREFLIGHT.json")
        return _preflight(
            repo_root=repo_root,
            job=job,
            plan=plan,
            population=population,
            output=output.resolve(),
            allow_missing_live_key=args.allow_missing_live_key,
        )
    if args.command == "run-job":
        job = spec.job(args.job)
        plan, population = _job_paths(args, job, repo_root)
        _validate_repetition_labels(plan, spec)
        _assert_dependencies_complete(
            job=job,
            spec=spec,
            output_root=args.output_root.resolve(),
            repo_root=repo_root,
        )
        _run_job(
            repo_root=repo_root,
            spec=spec,
            job=job,
            plan=plan,
            population=population,
            output_root=args.output_root.resolve(),
            resume=args.resume,
        )
        return 0
    if args.command == "run-stage":
        selected = [job for job in spec.jobs if job.stage == args.stage]
        if not selected:
            raise SystemExit(f"study stage has no jobs: {args.stage}")
        for job in selected:
            plan, population = resolve_job_paths(job=job, repo_root=repo_root)
            _validate_repetition_labels(plan, spec)
            _assert_dependencies_complete(
                job=job,
                spec=spec,
                output_root=args.output_root.resolve(),
                repo_root=repo_root,
            )
            _run_job(
                repo_root=repo_root,
                spec=spec,
                job=job,
                plan=plan,
                population=population,
                output_root=args.output_root.resolve(),
                resume=args.resume,
            )
        return 0
    if args.command == "run-ready":
        _run_ready_jobs(
            repo_root=repo_root,
            spec=spec,
            output_root=args.output_root.resolve(),
            resume=args.resume,
        )
        return 0
    if args.command == "run-all":
        complete = _run_complete_study(
            repo_root=repo_root,
            spec=spec,
            output_root=args.output_root.resolve(),
            report_dir=args.report_dir.resolve(),
            resume=args.resume,
            include_compatibility=not args.exclude_compatibility,
        )
        return 0 if complete else 3
    if args.command == "report-core":
        _report_core(
            repo_root=repo_root,
            spec=spec,
            result_root=args.result_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
        return 0
    if args.command == "report-primary":
        _report_primary(
            repo_root=repo_root,
            spec=spec,
            result_root=args.result_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
        return 0
    if args.command == "report-study":
        _report_study(
            repo_root=repo_root,
            spec=spec,
            result_root=args.result_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
        return 0
    raise AssertionError(args.command)


def _add_job_arguments(parser: argparse.ArgumentParser, *, output_required: bool) -> None:
    parser.add_argument("--job", required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--population", type=Path)
    if output_required:
        parser.add_argument("--output-root", type=Path, required=True)
    else:
        parser.add_argument("--output", type=Path)


def _job_paths(args, job: FinalStudyJob, repo_root: Path) -> tuple[Path, Path]:
    return resolve_job_paths(
        job=job,
        repo_root=repo_root,
        plan_override=args.plan,
        population_override=args.population,
    )


def _preflight(
    *,
    repo_root: Path,
    job: FinalStudyJob,
    plan: Path,
    population: Path,
    output: Path,
    allow_missing_live_key: bool,
) -> int:
    command = [
        sys.executable,
        "-m",
        "agentic_solver.cli.preflight_formal_campaign",
        "--repo-root",
        str(repo_root),
        "--plan",
        str(plan),
        "--population",
        str(population),
        "--mode",
        (
            "calibration"
            if job.runner in {"control_calibration", "feedback_bank"}
            else "corpus"
            if job.runner == "rag_corpus"
            else "formal"
        ),
        "--output",
        str(output),
    ]
    if allow_missing_live_key:
        command.append("--allow-missing-live-key")
    return _run(command, repo_root=repo_root).returncode


def _job_analysis_arguments(plan) -> list[str]:
    """Use the frozen campaign plan as the authority for job-level analysis."""
    return [
        "--bootstrap-samples",
        str(plan.bootstrap_samples),
        "--seed",
        str(plan.analysis_seed),
    ]


def _run_job(
    *,
    repo_root: Path,
    spec: FinalStudySpec,
    job: FinalStudyJob,
    plan: Path,
    population: Path,
    output_root: Path,
    resume: bool,
) -> None:
    result_root = output_root / job.job_id
    campaigns = result_root / "campaigns"
    aggregate = result_root / "aggregate"
    evidence = result_root / "evidence"
    if result_root.exists() and not resume:
        raise SystemExit(
            f"result root already exists for {job.job_id}; use a new root or hash-verified --resume"
        )
    result_root.mkdir(parents=True, exist_ok=True)
    _preflight(
        repo_root=repo_root,
        job=job,
        plan=plan,
        population=population,
        output=result_root / "PREFLIGHT.execution.json",
        allow_missing_live_key=False,
    )
    loaded = load_campaign_plan(plan, require_frozen=True)
    live = plan_requires_live_provider(loaded)
    provider_key = (
        PROVIDER_KEY_READERS[loaded.provider.provider]()
        if loaded.provider.provider in PROVIDER_KEY_READERS
        else None
    )
    if live and provider_key is None:
        raise SystemExit(
            f"live-provider job requires a process-level {loaded.provider.provider} key"
        )
    run_command = [sys.executable]
    if job.runner == "core":
        run_command.extend([str(repo_root / "scripts/run_final_core_system.py")])
    else:
        run_command.extend(["-m", "agentic_solver.cli.run_formal_campaign"])
    run_command.extend(["--plan", str(plan), "--output-dir", str(campaigns)])
    if live:
        run_command.append("--allow-live-api")
    if resume:
        run_command.append("--resume")
    _run(run_command, repo_root=repo_root, formal_resource_mode=True)

    if job.runner in {"control_calibration", "feedback_bank", "rag_corpus"}:
        _write_completion_marker(
            result_root=result_root,
            spec=spec,
            job=job,
            plan=plan,
            population=population,
            artifacts={"campaigns": str(campaigns)},
        )
        return

    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.aggregate_formal_campaign",
            "--input-dir",
            str(campaigns),
            "--output-dir",
            str(aggregate),
            "--population-manifest",
            str(population),
            "--campaign-plan",
            str(plan),
            *_job_analysis_arguments(loaded),
        ],
        repo_root=repo_root,
    )
    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.build_formal_evidence_bundle",
            "--campaign-root",
            str(campaigns),
            "--aggregate-dir",
            str(aggregate),
            "--output-dir",
            str(evidence),
            "--campaign-plan",
            str(plan),
            *_job_analysis_arguments(loaded),
        ],
        repo_root=repo_root,
    )
    _run(
        [
            sys.executable,
            "-m",
            "agentic_solver.cli.postflight_final_native_campaign",
            "--repo-root",
            str(repo_root),
            "--plan",
            str(plan),
            "--campaigns",
            str(campaigns),
            "--aggregate",
            str(aggregate),
            "--output",
            str(result_root / "POSTFLIGHT_AUDIT.json"),
        ],
        repo_root=repo_root,
    )
    _write_completion_marker(
        result_root=result_root,
        spec=spec,
        job=job,
        plan=plan,
        population=population,
        artifacts={
            "campaigns": str(campaigns),
            "aggregate": str(aggregate),
            "evidence": str(evidence),
            "postflight": str(result_root / "POSTFLIGHT_AUDIT.json"),
        },
    )


def _write_completion_marker(
    *,
    result_root: Path,
    spec: FinalStudySpec,
    job: FinalStudyJob,
    plan: Path,
    population: Path,
    artifacts: dict[str, str],
) -> None:
    loaded_plan = load_campaign_plan(plan, require_frozen=True)
    sentinels = _artifact_sentinel_bindings(
        result_root=result_root,
        artifacts=artifacts,
    )
    payload = {
        "schema_version": "atsolver-study-job-completion-v2",
        "study_id": spec.study_id,
        "job_id": job.job_id,
        "plan": str(plan.resolve()),
        "plan_sha256": loaded_plan.plan_sha256,
        "protocol_sha256": loaded_plan.protocol_sha256,
        "population": str(population.resolve()),
        "population_file_sha256": _file_sha256(population),
        "evidence_tier": job.evidence_tier,
        "provider_repetition_labels": spec.provider_repetition_labels,
        "artifacts": artifacts,
        "artifact_sentinels": sentinels,
        "completion_sha256": None,
    }
    payload["completion_sha256"] = canonical_sha256(payload)
    atomic_write_json(result_root / "STUDY_JOB_COMPLETE.json", payload)


def _artifact_sentinel_bindings(
    *, result_root: Path, artifacts: dict[str, str]
) -> dict[str, dict[str, str]]:
    """Bind the small completion/index files that certify each generated tree."""

    bindings: dict[str, dict[str, str]] = {}
    root = result_root.resolve()
    for artifact_id, raw_path in sorted(artifacts.items()):
        path = Path(raw_path).resolve()
        sentinel = (
            path / _STUDY_ARTIFACT_SENTINELS[artifact_id]
            if artifact_id in _STUDY_ARTIFACT_SENTINELS
            else path
        )
        if not sentinel.is_file():
            raise RuntimeError(
                f"study job artifact sentinel is missing:{artifact_id}:{sentinel}"
            )
        if not sentinel.is_relative_to(root):
            raise RuntimeError(
                f"study job artifact sentinel escapes its result root:{sentinel}"
            )
        bindings[artifact_id] = {
            "path": str(sentinel),
            "sha256": _file_sha256(sentinel),
        }
    return bindings


def load_verified_study_job_completion(
    *,
    result_root: Path,
    job: FinalStudyJob,
    spec: FinalStudySpec,
    repo_root: Path,
) -> dict:
    """Load a study-level marker only after its plan, population and sentinels agree."""

    marker_path = result_root / job.job_id / "STUDY_JOB_COMPLETE.json"
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"study completion marker is unreadable:{job.job_id}") from exc
    if payload.get("schema_version") != "atsolver-study-job-completion-v2":
        raise ValueError(f"study completion marker schema is not current:{job.job_id}")
    observed = payload.get("completion_sha256")
    unsigned = {**payload, "completion_sha256": None}
    if observed != canonical_sha256(unsigned):
        raise ValueError(f"study completion marker hash mismatch:{job.job_id}")
    if payload.get("study_id") != spec.study_id:
        raise ValueError(f"study completion marker study mismatch:{job.job_id}")
    if payload.get("job_id") != job.job_id:
        raise ValueError(f"study completion marker job mismatch:{job.job_id}")
    if payload.get("evidence_tier") != job.evidence_tier:
        raise ValueError(f"study completion evidence tier mismatch:{job.job_id}")
    if payload.get("provider_repetition_labels") != spec.provider_repetition_labels:
        raise ValueError(f"study completion repetition labels mismatch:{job.job_id}")
    if job.frozen_plan is None:
        raise ValueError(f"completed study job has no frozen plan:{job.job_id}")

    expected_plan = _resolve_from_repo(repo_root, job.frozen_plan)
    expected_population = _resolve_from_repo(repo_root, job.population_manifest)
    recorded_plan = Path(str(payload.get("plan") or "")).resolve()
    recorded_population = Path(str(payload.get("population") or "")).resolve()
    if recorded_plan != expected_plan:
        raise ValueError(f"study completion plan path mismatch:{job.job_id}")
    if recorded_population != expected_population:
        raise ValueError(f"study completion population path mismatch:{job.job_id}")
    loaded_plan = load_campaign_plan(expected_plan, require_frozen=True)
    if payload.get("plan_sha256") != loaded_plan.plan_sha256:
        raise ValueError(f"study completion plan hash mismatch:{job.job_id}")
    if payload.get("protocol_sha256") != loaded_plan.protocol_sha256:
        raise ValueError(f"study completion protocol hash mismatch:{job.job_id}")
    if payload.get("population_file_sha256") != _file_sha256(expected_population):
        raise ValueError(f"study completion population hash mismatch:{job.job_id}")

    artifacts = payload.get("artifacts")
    sentinels = payload.get("artifact_sentinels")
    if not isinstance(artifacts, dict) or not isinstance(sentinels, dict):
        raise ValueError(f"study completion artifact bindings are missing:{job.job_id}")
    expected_sentinel_ids = set(artifacts)
    if set(sentinels) != expected_sentinel_ids:
        raise ValueError(f"study completion artifact binding set mismatch:{job.job_id}")
    job_root = (result_root / job.job_id).resolve()
    for artifact_id, binding in sentinels.items():
        if not isinstance(binding, dict):
            raise ValueError(
                f"study completion artifact binding is malformed:{job.job_id}:{artifact_id}"
            )
        artifact_path = Path(str(artifacts[artifact_id])).resolve()
        expected_sentinel = (
            artifact_path / _STUDY_ARTIFACT_SENTINELS[artifact_id]
            if artifact_id in _STUDY_ARTIFACT_SENTINELS
            else artifact_path
        )
        recorded_sentinel = Path(str(binding.get("path") or "")).resolve()
        if recorded_sentinel != expected_sentinel or not recorded_sentinel.is_relative_to(
            job_root
        ):
            raise ValueError(
                f"study completion artifact path mismatch:{job.job_id}:{artifact_id}"
            )
        if not recorded_sentinel.is_file() or binding.get("sha256") != _file_sha256(
            recorded_sentinel
        ):
            raise ValueError(
                f"study completion artifact hash mismatch:{job.job_id}:{artifact_id}"
            )
    if "postflight" in sentinels:
        postflight = json.loads(
            Path(str(sentinels["postflight"]["path"])).read_text(encoding="utf-8")
        )
        if postflight.get("status") != "passed":
            raise ValueError(f"study completion postflight did not pass:{job.job_id}")
    return payload


# Compatibility alias for existing internal callers and downstream imports.
_load_verified_study_job_completion = load_verified_study_job_completion


def _resolve_from_repo(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_job_is_complete(
    *, result_root: Path, job: FinalStudyJob, spec: FinalStudySpec, repo_root: Path
) -> bool:
    marker = result_root / job.job_id / "STUDY_JOB_COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        _load_verified_study_job_completion(
            result_root=result_root,
            job=job,
            spec=spec,
            repo_root=repo_root,
        )
    except ValueError as exc:
        raise SystemExit(
            f"refusing to use invalid study completion marker for {job.job_id}: {exc}"
        ) from exc
    return True


def _run_ready_jobs(
    *, repo_root: Path, spec: FinalStudySpec, output_root: Path, resume: bool
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    executed: list[str] = []
    skipped_complete: list[str] = []
    blocked: dict[str, str] = {}
    pending = list(spec.jobs)
    while pending:
        progress = False
        next_pending: list[FinalStudyJob] = []
        for job in pending:
            if _verified_job_is_complete(
                result_root=output_root,
                job=job,
                spec=spec,
                repo_root=repo_root,
            ):
                skipped_complete.append(job.job_id)
                progress = True
                continue
            if job.blocked_reason is not None:
                blocked[job.job_id] = job.blocked_reason
                continue
            if job.frozen_plan is None:
                blocked[job.job_id] = "frozen_plan_missing"
                continue
            missing_dependencies = [
                dependency
                for dependency in job.dependencies
                if not _verified_job_is_complete(
                    result_root=output_root,
                    job=spec.job(dependency),
                    spec=spec,
                    repo_root=repo_root,
                )
            ]
            if missing_dependencies:
                next_pending.append(job)
                continue
            plan, population = resolve_job_paths(job=job, repo_root=repo_root)
            _validate_repetition_labels(plan, spec)
            _run_job(
                repo_root=repo_root,
                spec=spec,
                job=job,
                plan=plan,
                population=population,
                output_root=output_root,
                resume=resume,
            )
            executed.append(job.job_id)
            progress = True
        if not progress:
            for job in next_pending:
                blocked[job.job_id] = "dependencies_incomplete:" + ",".join(
                    job.dependencies
                )
            break
        pending = next_pending
    print(
        json.dumps(
            {
                "status": "all_currently_runnable_jobs_complete",
                "study_id": spec.study_id,
                "executed": executed,
                "skipped_complete": sorted(set(skipped_complete)),
                "blocked": dict(sorted(blocked.items())),
                "next_step": (
                    "prepare dependent assets after rag_corpus, review and freeze the "
                    "successor plans, then rerun run-ready"
                    if any(
                        key in blocked
                        for key in (
                            "mechanism_rq2_fixed_parent",
                            "c4_retrieval_channels",
                        )
                    )
                    else "build the complete study report"
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _run_complete_study(
    *,
    repo_root: Path,
    spec: FinalStudySpec,
    output_root: Path,
    report_dir: Path,
    resume: bool,
    include_compatibility: bool,
) -> bool:
    """Execute every paper job in order, never bypassing a blocked checkpoint."""

    output_root.mkdir(parents=True, exist_ok=True)
    _preflight_frozen_study_jobs(
        repo_root=repo_root,
        spec=spec,
        output_root=output_root,
        include_compatibility=include_compatibility,
    )
    completed: list[str] = []
    skipped: list[str] = []
    for job in paper_execution_jobs(
        spec, include_compatibility=include_compatibility
    ):
        if _verified_job_is_complete(
            result_root=output_root,
            job=job,
            spec=spec,
            repo_root=repo_root,
        ):
            skipped.append(job.job_id)
            continue
        missing_dependencies = [
            dependency
            for dependency in job.dependencies
            if not _verified_job_is_complete(
                result_root=output_root,
                job=spec.job(dependency),
                spec=spec,
                repo_root=repo_root,
            )
        ]
        reason = job.blocked_reason
        if reason is None and job.frozen_plan is None:
            reason = "frozen_plan_missing"
        if missing_dependencies:
            reason = "dependencies_incomplete:" + ",".join(missing_dependencies)
        if reason is not None:
            payload = {
                "schema_version": "atsolver-study-checkpoint-v1",
                "status": "paused_at_prespecified_checkpoint",
                "study_id": spec.study_id,
                "next_job": job.job_id,
                "reason": reason,
                "completed_this_invocation": completed,
                "previously_complete": skipped,
                "next_step": _dependent_asset_next_step(job.job_id),
            }
            checkpoint = output_root / "STUDY_CHECKPOINT.json"
            checkpoint.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(payload, indent=2, sort_keys=True))
            return False
        plan, population = resolve_job_paths(job=job, repo_root=repo_root)
        _validate_repetition_labels(plan, spec)
        _run_job(
            repo_root=repo_root,
            spec=spec,
            job=job,
            plan=plan,
            population=population,
            output_root=output_root,
            resume=resume,
        )
        completed.append(job.job_id)

    _report_study(
        repo_root=repo_root,
        spec=spec,
        result_root=output_root,
        output_dir=report_dir,
    )
    checkpoint = output_root / "STUDY_CHECKPOINT.json"
    checkpoint.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "status": "complete_paper_study_and_reports",
                "study_id": spec.study_id,
                "completed_this_invocation": completed,
                "previously_complete": skipped,
                "report_dir": str(report_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return True


def _preflight_frozen_study_jobs(
    *,
    repo_root: Path,
    spec: FinalStudySpec,
    output_root: Path,
    include_compatibility: bool,
) -> Path:
    """Audit every currently frozen job before the first provider call.

    Dependent targets that are still intentionally blocked are checked after
    their successor spec is reviewed and frozen.  Re-running this gate at each
    resume point also detects code, native receipt, population, or environment
    drift between checkpoints.
    """

    preflight_root = output_root / "study_preflight"
    preflight_root.mkdir(parents=True, exist_ok=True)
    checked: list[dict[str, str]] = []
    blocked: dict[str, str] = {}
    for job in paper_execution_jobs(
        spec, include_compatibility=include_compatibility
    ):
        if job.blocked_reason is not None or job.frozen_plan is None:
            blocked[job.job_id] = job.blocked_reason or "frozen_plan_missing"
            continue
        plan, population = resolve_job_paths(job=job, repo_root=repo_root)
        _validate_repetition_labels(plan, spec)
        report_path = preflight_root / f"{job.job_id}.json"
        _preflight(
            repo_root=repo_root,
            job=job,
            plan=plan,
            population=population,
            output=report_path,
            allow_missing_live_key=False,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "pass":
            raise SystemExit(f"study preflight failed for {job.job_id}")
        checked.append(
            {
                "job_id": job.job_id,
                "report": str(report_path),
                "report_sha256": _file_sha256(report_path),
            }
        )
    if not checked:
        raise SystemExit("study spec contains no frozen jobs to preflight")
    payload = {
        "schema_version": "atsolver-study-preflight-index-v1",
        "status": "pass",
        "study_id": spec.study_id,
        "checked_jobs": checked,
        "blocked_checkpoints": dict(sorted(blocked.items())),
        "provider_calls_made": 0,
    }
    payload["index_sha256"] = canonical_sha256(payload)
    index = preflight_root / "STUDY_PREFLIGHT_INDEX.json"
    atomic_write_json(index, payload)
    return index


def _dependent_asset_next_step(job_id: str) -> str:
    return {
        "mechanism_rq2_fixed_parent": (
            "build and audit the RQ2 placebo bank from rq2_feedback_bank_source, "
            "seal its successor plan, then resume run-all"
        ),
        "mechanism_rq3_m_amortization": (
            "build and audit the RQ3-M frozen control bundle from "
            "rq3_m_control_calibration, seal its successor plan, then resume run-all"
        ),
        "c4_retrieval_channels": (
            "build and audit the verifier-backed C4 corpus from "
            "c4_experience_corpus, bind its successor plan, then resume run-all"
        ),
        "rag_rq4_off_vs_compatible": (
            "build and audit the verifier-backed corpus from rag_corpus, seal the "
            "RQ4 successor plan, then resume run-all"
        ),
    }.get(job_id, "freeze the exact current-hash plan and resume run-all")


def _assert_dependencies_complete(
    *,
    job: FinalStudyJob,
    spec: FinalStudySpec,
    output_root: Path,
    repo_root: Path,
) -> None:
    missing = [
        dependency
        for dependency in job.dependencies
        if not _verified_job_is_complete(
            result_root=output_root,
            job=spec.job(dependency),
            spec=spec,
            repo_root=repo_root,
        )
    ]
    if missing:
        raise SystemExit(f"{job.job_id} has incomplete dependencies: {missing}")


def _validate_repetition_labels(plan_path: Path, spec: FinalStudySpec) -> None:
    plan = load_campaign_plan(plan_path, require_frozen=True)
    if list(plan.seeds) != spec.provider_repetition_labels:
        raise SystemExit(
            "plan repetition labels do not match the prespecified study labels: "
            f"plan={list(plan.seeds)}, study={spec.provider_repetition_labels}"
        )


def _report_core(
    *, repo_root: Path, spec: FinalStudySpec, result_root: Path, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    core_jobs = [job for job in spec.jobs if job.stage == "core"]
    command = [
        sys.executable,
        str(repo_root / "scripts/compare_final_core_systems.py"),
        "--output-dir",
        str(output_dir / "canonical_seven"),
        "--bootstrap-samples",
        str(spec.bootstrap_samples),
        "--seed",
        str(spec.bootstrap_seed),
    ]
    for job in core_jobs:
        aggregate = result_root / job.job_id / "aggregate"
        command.extend(
            ["--system", f"{job.job_id.removeprefix('core_')}={aggregate}"]
        )
    _run(command, repo_root=repo_root)

    ablation_job = next(
        (job for job in spec.jobs if job.stage == "matched_call_ablation"), None
    )
    if ablation_job is not None:
        seeded = result_root / "core_best_of_n_seeded_atsolver" / "aggregate"
        ablation = result_root / ablation_job.job_id / "aggregate"
        if seeded.is_dir() and ablation.is_dir():
            _run(
                [
                    sys.executable,
                    str(repo_root / "scripts/compare_final_core_systems.py"),
                    "--allow-system-subset",
                    "--system",
                    f"best_of_n_seeded_atsolver={seeded}",
                    "--system",
                    f"independent_best_of_total_calls_ablation={ablation}",
                    "--output-dir",
                    str(output_dir / "matched_total_calls"),
                    "--bootstrap-samples",
                    str(spec.bootstrap_samples),
                    "--seed",
                    str(spec.bootstrap_seed),
                ],
                repo_root=repo_root,
            )


def _report_study(
    *, repo_root: Path, spec: FinalStudySpec, result_root: Path, output_dir: Path
) -> None:
    required_stages = {
        "core",
        "matched_call_ablation",
        "mechanism",
        "control_calibration",
        "feedback_bank",
        "rag_corpus",
        "multimodal",
        "resource_sweep",
        "retrieval",
        "sensitivity",
    }
    required_jobs = [job for job in spec.jobs if job.stage in required_stages]
    missing = [
        job.job_id
        for job in required_jobs
        if not _verified_job_is_complete(
            result_root=result_root,
            job=job,
            spec=spec,
            repo_root=repo_root,
        )
    ]
    if missing:
        raise SystemExit(f"complete-study report has unfinished jobs: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    primary_report = _report_primary(
        repo_root=repo_root,
        spec=spec,
        result_root=result_root,
        output_dir=output_dir / "primary",
    )
    _report_core(
        repo_root=repo_root,
        spec=spec,
        result_root=result_root,
        output_dir=output_dir / "core",
    )
    sensitivity_reports = _report_sensitivity(
        repo_root=repo_root,
        spec=spec,
        result_root=result_root,
        output_dir=output_dir / "sensitivity",
    )
    jobs = []
    for job in spec.jobs:
        job_root = result_root / job.job_id
        marker = job_root / "STUDY_JOB_COMPLETE.json"
        complete = _verified_job_is_complete(
            result_root=result_root,
            job=job,
            spec=spec,
            repo_root=repo_root,
        )
        jobs.append(
            {
                "job_id": job.job_id,
                "stage": job.stage,
                "evidence_tier": job.evidence_tier,
                "complete": complete,
                "completion_marker": str(marker) if complete else None,
                "aggregate": (
                    str(job_root / "aggregate")
                    if (job_root / "aggregate").is_dir()
                    else None
                ),
                "evidence": (
                    str(job_root / "evidence")
                    if (job_root / "evidence").is_dir()
                    else None
                ),
            }
        )
    payload = {
        "schema_version": "atsolver-complete-study-report-index-v1",
        "study_id": spec.study_id,
        "provider_repetition_labels": spec.provider_repetition_labels,
        "bootstrap_samples": spec.bootstrap_samples,
        "pooling_rule": spec.pooling_rule,
        "canonical_core_report": str(output_dir / "core/canonical_seven"),
        "primary_report": str(primary_report),
        "matched_total_call_report": str(output_dir / "core/matched_total_calls"),
        "sensitivity_reports": sensitivity_reports,
        "jobs": jobs,
    }
    (output_dir / "STUDY_REPORT_INDEX.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _report_primary(
    *, repo_root: Path, spec: FinalStudySpec, result_root: Path, output_dir: Path
) -> Path:
    """Collect every claim-facing table, ledger and figure in one package."""

    primary_jobs = [job for job in spec.jobs if job.required_for_primary_claim]
    paper_claim_order = {
        "mechanism_rq1_matched_feedback": 0,
        "mechanism_rq2_fixed_parent": 1,
        "c2_multimodal_channels": 2,
        "c3_memory_cap_sweep": 3,
        "c4_retrieval_channels": 4,
        "mechanism_rq3_m_amortization": 5,
        "mechanism_rq3_q_lifecycle": 6,
        "mechanism_rq3_q_policy_transition": 7,
    }
    primary_jobs.sort(key=lambda job: paper_claim_order.get(job.job_id, 999))
    missing = [
        job.job_id
        for job in primary_jobs
        if not _verified_job_is_complete(
            result_root=result_root,
            job=job,
            spec=spec,
            repo_root=repo_root,
        )
    ]
    if missing:
        raise SystemExit(f"primary report has unfinished jobs: {missing}")

    # Every claim-bearing job needs a registered table, so a contribution cannot
    # be added to the study without deciding what it reports.
    expected_artifacts = {
        "mechanism_rq1_matched_feedback": {
            "claim": "C1/RQ1 matched feedback ladder",
            "table": "primary_rq1_matched_feedback_table.tex",
            "ledgers": ["success_at_k.csv"],
            "figure": "rq1_success_at_k",
        },
        "mechanism_rq2_fixed_parent": {
            "claim": "C1/RQ2 fixed-parent attribution",
            "table": "primary_rq2_fixed_parent_feedback_table.tex",
            "ledgers": ["f2_parent_child_ledger.csv"],
            "figure": "f2_feedback_recovery",
        },
        "mechanism_rq3_m_amortization": {
            "claim": "C5-M multi-RHS setup amortization",
            "table": "primary_rq3m_setup_amortization_table.tex",
            "ledgers": [
                "rq3m_primary_amortization.csv",
                "rq3m_setup_class_by_k.csv",
            ],
            "figure": "rq3m_setup_class_and_break_even",
        },
        "mechanism_rq3_q_lifecycle": {
            "claim": "C5-Q all-changed sequence lifecycle",
            "table": "primary_c5q_sequence_lifecycle_table.tex",
            "ledgers": ["rq3q_sequence_steps.csv"],
            "figure": "c5_q_sequence_cumulative_cost",
        },
        "mechanism_rq3_q_policy_transition": {
            "claim": "C5-Q mixed-transition lifecycle",
            "table": "primary_c5q_sequence_lifecycle_table.tex",
            "ledgers": ["rq3q_sequence_steps.csv"],
            "figure": "c5_q_sequence_cumulative_cost",
        },
        "c2_multimodal_channels": {
            "claim": "C2 multimodal matrix evidence",
            "table": "primary_c2_multimodal_channel_table.tex",
            "ledgers": ["c2_channel_ledger.csv"],
            "figure": "c2_multimodal_channel_outcomes",
        },
        "c3_memory_cap_sweep": {
            "claim": "C3 RAM-aware configuration",
            "table": "primary_c3_memory_adaptation_table.tex",
            "ledgers": [
                "c3_resource_condition_ledger.csv",
                "c3_cap_conditioned_adaptation_ledger.csv",
            ],
            "figure": "c3_ram_conditioned_adaptation",
        },
        "c4_retrieval_channels": {
            "claim": "C4 knowledge and experience",
            "table": "primary_c4_retrieval_table.tex",
            "ledgers": ["c4_retrieval_channel_ledger.csv"],
            "figure": "c4_retrieval_wasted_trials",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir = output_dir / "tables"
    ledger_dir = output_dir / "ledgers"
    figure_dir = output_dir / "figures"
    metadata_dir = output_dir / "metadata"
    for directory in (table_dir, ledger_dir, figure_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    copied_artifacts: list[Path] = []
    for job in primary_jobs:
        evidence = result_root / job.job_id / "evidence"
        summary = evidence / "public/evidence_bundle_summary.json"
        effects = evidence / "public/extended_effect_sizes.csv"
        claims = evidence / "public/claim_evidence_matrix.json"
        specification = expected_artifacts.get(job.job_id)
        if specification is None:
            raise SystemExit(f"primary job has no registered claim artifacts: {job.job_id}")
        table_name = str(specification["table"])
        source_table = evidence / "public" / table_name
        source_ledgers = [
            evidence / "public" / str(name)
            for name in specification["ledgers"]
        ]
        source_figures = [
            evidence / "figures" / f"{specification['figure']}{suffix}"
            for suffix in (".pdf", ".svg", ".png")
        ]
        for required in (
            summary,
            effects,
            claims,
            source_table,
            *source_ledgers,
            *source_figures,
        ):
            if not required.is_file():
                raise SystemExit(f"primary evidence artifact is missing: {required}")
        # C5-Q has two distinct sequence protocols that intentionally render
        # the same table/figure schema. Namespace all copied artifacts by job
        # so one completed protocol cannot overwrite the other in the primary
        # package.
        destination = table_dir / f"{job.job_id}__{table_name}"
        shutil.copy2(source_table, destination)
        copied_artifacts.append(destination)
        ledger_destinations = []
        for source in source_ledgers:
            target = ledger_dir / f"{job.job_id}__{source.name}"
            shutil.copy2(source, target)
            copied_artifacts.append(target)
            ledger_destinations.append(str(target))
        figure_destinations = []
        for source in source_figures:
            target = figure_dir / f"{job.job_id}__{source.name}"
            shutil.copy2(source, target)
            copied_artifacts.append(target)
            figure_destinations.append(str(target))
        metadata_destinations = {}
        for label, source in (
            ("summary", summary),
            ("effect_sizes", effects),
            ("claim_matrix", claims),
        ):
            target = metadata_dir / f"{job.job_id}__{source.name}"
            shutil.copy2(source, target)
            copied_artifacts.append(target)
            metadata_destinations[label] = str(target)
        jobs.append(
            {
                "job_id": job.job_id,
                "claim": specification["claim"],
                "evidence_tier": job.evidence_tier,
                "summary": str(
                    Path(metadata_destinations["summary"]).relative_to(output_dir)
                ),
                "effect_sizes": str(
                    Path(metadata_destinations["effect_sizes"]).relative_to(output_dir)
                ),
                "claim_matrix": str(
                    Path(metadata_destinations["claim_matrix"]).relative_to(output_dir)
                ),
                "latex_table": str(destination.relative_to(output_dir)),
                "ledgers": [
                    str(Path(path).relative_to(output_dir))
                    for path in ledger_destinations
                ],
                "figures": [
                    str(Path(path).relative_to(output_dir))
                    for path in figure_destinations
                ],
            }
        )
    table_include = output_dir / "PRIMARY_TABLES.tex"
    table_include.write_text(
        "% Generated primary-table include file; compile from this directory.\n"
        + "\n".join(
            f"\\input{{tables/{Path(str(row['latex_table'])).name}}}"
            for row in jobs
        )
        + "\n",
        encoding="utf-8",
    )
    copied_artifacts.append(table_include)
    readme = output_dir / "README.md"
    readme.write_text(
        "# ATSolver primary evidence package\n\n"
        "This directory is generated from completed, hash-bound evidence bundles. "
        "Tables contain claim-facing summaries; ledgers retain denominators and "
        "failure accounting; every figure is provided as PDF, SVG and PNG.\n\n"
        "| Claim | Job | Table | Ledgers | Figure stem |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(
            "| {claim} | `{job}` | `{table}` | {ledgers} | `{figure}` |".format(
                claim=row["claim"],
                job=row["job_id"],
                table=Path(str(row["latex_table"])).name,
                ledgers=", ".join(
                    f"`{Path(path).name}`" for path in row["ledgers"]
                ),
                figure=Path(row["figures"][0]).stem,
            )
            for row in jobs
        )
        + "\n\nDo not pool rows across jobs or evidence tiers. Read every timing result "
        "beside unconditional contract satisfaction and the stated denominator.\n",
        encoding="utf-8",
    )
    copied_artifacts.append(readme)
    index = output_dir / "PRIMARY_REPORT_INDEX.json"
    payload = {
        "schema_version": "atsolver-primary-report-index-v2",
        "study_id": spec.study_id,
        "primary_research_questions": spec.primary_research_questions,
        "primary_contrasts": spec.primary_contrasts,
        "provider_repetition_labels": spec.provider_repetition_labels,
        "bootstrap_samples": spec.bootstrap_samples,
        "jobs": jobs,
        "artifact_sha256s": {
            str(path.relative_to(output_dir)): _file_sha256(path)
            for path in sorted(copied_artifacts)
        },
    }
    payload["report_sha256"] = canonical_sha256(payload)
    index.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index


def _report_sensitivity(
    *, repo_root: Path, spec: FinalStudySpec, result_root: Path, output_dir: Path
) -> dict[str, str]:
    groups = {
        "repair_slack": [
            (
                "atsolver",
                result_root / "core_atsolver/aggregate",
            ),
            (
                "atsolver_r2",
                result_root / "sensitivity_repair_slack_2/aggregate",
            ),
            (
                "atsolver_r6",
                result_root / "sensitivity_repair_slack_6/aggregate",
            ),
        ],
        "best_of_n_width": [
            (
                "expert_guided_best_of_n",
                result_root / "core_expert_guided_best_of_n/aggregate",
            ),
            (
                "expert_guided_best_of_n_n6",
                result_root / "sensitivity_best_of_n_width_6/aggregate",
            ),
            (
                "expert_guided_best_of_n_n12",
                result_root / "sensitivity_best_of_n_width_12/aggregate",
            ),
        ],
        "frontier_width": [
            (
                "best_of_n_seeded_atsolver",
                result_root / "core_best_of_n_seeded_atsolver/aggregate",
            ),
            (
                "best_of_n_seeded_atsolver_k3",
                result_root / "sensitivity_frontier_width_3/aggregate",
            ),
        ],
    }
    outputs: dict[str, str] = {}
    for group, systems in groups.items():
        destination = output_dir / group
        command = [
            sys.executable,
            str(repo_root / "scripts/compare_final_core_systems.py"),
            "--allow-system-subset",
            "--output-dir",
            str(destination),
            "--bootstrap-samples",
            str(spec.bootstrap_samples),
            "--seed",
            str(spec.bootstrap_seed),
        ]
        for system_id, aggregate in systems:
            command.extend(["--system", f"{system_id}={aggregate}"])
        _run(command, repo_root=repo_root)
        outputs[group] = str(destination)
    # Each matched-budget job already contains its valid within-budget paired
    # independent-vs-structured comparison. A cross-budget pooled contrast is
    # not an estimand, so preserve those two evidence packages without inventing
    # one through the single-arm core comparator above.
    budget_dir = output_dir / "matched_proposal_budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    budget_jobs = [
        (2, "sensitivity_rq1_budget_2"),
        (3, "mechanism_rq1_matched_feedback"),
        (6, "sensitivity_rq1_budget_6"),
    ]
    known_jobs = {job.job_id for job in spec.jobs}
    missing_jobs = [job_id for _, job_id in budget_jobs if job_id not in known_jobs]
    if missing_jobs:
        raise SystemExit(
            "matched-budget sensitivity jobs are absent from the study spec: "
            f"{missing_jobs}"
        )
    atomic_write_json(
        budget_dir / "SENSITIVITY_INDEX.json",
        {
            "schema_version": "atsolver-rq1-budget-sensitivity-index-v1",
            "comparison": (
                "within_budget_independent_best_of_n_vs_structured_free_parent; "
                "never_pool_or_interpret_as_a_cross_budget_effect"
            ),
            "conditions": [
                {
                    "proposal_and_execution_budget": budget,
                    "job_id": job_id,
                    "aggregate": str(result_root / job_id / "aggregate"),
                    "evidence": str(result_root / job_id / "evidence"),
                }
                for budget, job_id in budget_jobs
            ],
        },
    )
    outputs["matched_proposal_budget"] = str(budget_dir)
    return outputs


def _run(
    command: list[str], *, repo_root: Path, formal_resource_mode: bool = False
) -> subprocess.CompletedProcess:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repo_root / "src")
    if formal_resource_mode:
        environment["ATSOLVER_NATIVE_RESOURCE_MODE"] = "formal"
    return subprocess.run(command, cwd=repo_root, env=environment, check=True)


if __name__ == "__main__":
    raise SystemExit(main())

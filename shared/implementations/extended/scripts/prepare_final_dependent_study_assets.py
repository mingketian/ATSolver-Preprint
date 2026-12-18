#!/usr/bin/env python3
"""Prepare the audited secondary RQ4 draft after the disjoint RAG corpus run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.cli.run_final_research_study import (
    load_verified_study_job_completion,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--study-spec", type=Path, required=True)
    parser.add_argument("--study-result-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    source_spec_path = _resolve(repo_root, args.study_spec)
    study_result_root = _resolve(repo_root, args.study_result_root)
    output_root = _resolve(repo_root, args.output_root)
    if output_root.exists():
        raise SystemExit(
            "dependent-asset output already exists; preserve it and choose a new path"
        )
    corpus_campaigns = study_result_root / "rag_corpus/campaigns"
    if not corpus_campaigns.is_dir():
        raise SystemExit("the disjoint rag_corpus study job is not complete")

    spec = load_final_study_spec(source_spec_path)
    source_job = spec.job("rag_corpus")
    population = _resolve(repo_root, Path(source_job.population_manifest))
    try:
        completion = load_verified_study_job_completion(
            result_root=study_result_root,
            job=source_job,
            spec=spec,
            repo_root=repo_root,
        )
    except ValueError as exc:
        raise SystemExit(f"RAG corpus completion verification failed: {exc}") from exc
    completed_campaigns = Path(
        str((completion.get("artifacts") or {}).get("campaigns") or "")
    ).resolve()
    if completed_campaigns != corpus_campaigns.resolve():
        raise SystemExit("corpus completion campaign path does not match the result root")
    completed_plan = Path(str(completion.get("plan") or "")).resolve()
    loaded_completed_plan = load_campaign_plan(completed_plan, require_frozen=True)
    if list(loaded_completed_plan.seeds) != spec.provider_repetition_labels:
        raise SystemExit("completed corpus plan repetitions do not match the study spec")
    rq4_base = _candidate_path(spec, "rag_rq4_off_vs_compatible", repo_root)
    temporary = output_root.with_name(f".{output_root.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise SystemExit(f"temporary output already exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        corpus = temporary / "frozen_experience_corpus.json"
        corpus_manifest = temporary / "frozen_experience_corpus.manifest.json"
        promotion_log = temporary / "frozen_experience_corpus.promotion_log.json"
        rq4_plan = temporary / "rq4_off_vs_compatible.candidate.json"

        _run(
            repo_root,
            "agentic_solver.cli.build_formal_frozen_corpus",
            "--campaign-root",
            str(corpus_campaigns),
            "--population-manifest",
            str(population),
            "--corpus-id",
            "final-native-verifier-backed-corpus",
            "--corpus-output",
            str(corpus),
            "--manifest-output",
            str(corpus_manifest),
            "--promotion-log-output",
            str(promotion_log),
        )
        _run(
            repo_root,
            "agentic_solver.cli.audit_formal_rag",
            "--corpus",
            str(corpus),
            "--population",
            str(population),
            "--output",
            str(temporary / "CORPUS_AUDIT.json"),
        )
        _run(
            repo_root,
            "agentic_solver.cli.build_formal_rag_plan",
            "--base-plan",
            str(rq4_base),
            "--population",
            str(population),
            "--corpus",
            str(corpus),
            "--output",
            str(rq4_plan),
            "--retrieval-limit",
            "4",
        )
        _run(
            repo_root,
            "agentic_solver.cli.audit_formal_rag",
            "--corpus",
            str(corpus),
            "--population",
            str(population),
            "--plan",
            str(rq4_plan),
            "--output",
            str(temporary / "RQ4_CANDIDATE_AUDIT.json"),
        )
        final_rq4 = output_root / rq4_plan.name
        successor = successor_study_spec(
            source=spec,
            rq4_candidate=final_rq4,
            repo_root=repo_root,
            output_label=output_root.name,
        )
        _validate_dependent_plan(rq4_plan, successor)
        (temporary / "STUDY_SPEC.candidate.json").write_text(
            successor.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        index = {
            "schema_version": "atsolver-final-dependent-assets-v1",
            "status": "drafts_require_review_binding_approval_and_atomic_freeze",
            "source_study_spec": str(source_spec_path),
            "source_study_spec_sha256": canonical_sha256(
                json.loads(source_spec_path.read_text(encoding="utf-8"))
            ),
            "corpus_campaigns": str(corpus_campaigns),
            "assets": {
                "frozen_retrieval_corpus": corpus.name,
                "frozen_retrieval_corpus_manifest": corpus_manifest.name,
                "frozen_retrieval_promotion_log": promotion_log.name,
                "rq4_candidate_plan": rq4_plan.name,
                "successor_study_spec": "STUDY_SPEC.candidate.json",
            },
        }
        (temporary / "DEPENDENT_ASSET_INDEX.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(output_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "status": "dependent_candidates_prepared_not_frozen",
                "output_root": str(output_root),
                "study_spec": str(output_root / "STUDY_SPEC.candidate.json"),
            },
            sort_keys=True,
        )
    )
    return 0


def successor_study_spec(
    *,
    source: FinalStudySpec,
    rq4_candidate: Path,
    repo_root: Path,
    output_label: str,
) -> FinalStudySpec:
    """Return a successor manifest without promoting either draft to frozen."""

    jobs = []
    for job in source.jobs:
        if job.job_id == "rag_rq4_off_vs_compatible":
            jobs.append(
                job.model_copy(
                    update={
                        "candidate_plan": _path_for_spec(rq4_candidate, repo_root),
                        "frozen_plan": None,
                        "dependencies": ["rag_corpus"],
                        "blocked_reason": None,
                    }
                )
            )
        else:
            jobs.append(job)
    return source.model_copy(
        update={
            "study_id": f"{source.study_id}-dependent-assets-{output_label}",
            "jobs": jobs,
        }
    )


def _validate_dependent_plan(path: Path, spec: FinalStudySpec) -> None:
    plan = load_campaign_plan(path, require_frozen=False)
    if plan.status != "draft":
        raise ValueError(f"dependent plan was unexpectedly promoted: {path}")
    if list(plan.seeds) != spec.provider_repetition_labels:
        raise ValueError(f"dependent plan repetition labels drifted: {path}")


def _candidate_path(spec: FinalStudySpec, job_id: str, root: Path) -> Path:
    candidate = spec.job(job_id).candidate_plan
    if candidate is None:
        raise SystemExit(f"{job_id} has no candidate plan")
    path = _resolve(root, Path(candidate))
    if not path.is_file():
        raise SystemExit(f"candidate plan is missing: {path}")
    return path


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _path_for_spec(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


def _run(repo_root: Path, module: str, *arguments: str) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repo_root / "src")
    subprocess.run(
        [sys.executable, "-m", module, *arguments],
        cwd=repo_root,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

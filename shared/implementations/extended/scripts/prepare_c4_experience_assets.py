#!/usr/bin/env python3
"""Build the frozen C4 corpus and a successor C4 plan after development runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contribution_context import (
    bind_c4_experience_corpus,
)
from agentic_solver.formal_protocol.corpus_builder import (
    build_frozen_corpus_from_campaigns,
)
from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json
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
    spec_path = _resolve(repo_root, args.study_spec)
    result_root = _resolve(repo_root, args.study_result_root)
    output_root = _resolve(repo_root, args.output_root)
    if output_root.exists():
        raise SystemExit(
            "C4 dependent-asset output already exists; preserve it and choose a new path"
        )

    spec = load_final_study_spec(spec_path)
    source_job = spec.job("c4_experience_corpus")
    source_root = result_root / source_job.job_id
    campaign_root = source_root / "campaigns"
    if not campaign_root.is_dir():
        raise SystemExit("the c4_experience_corpus source job is not complete")
    try:
        completion = load_verified_study_job_completion(
            result_root=result_root,
            job=source_job,
            spec=spec,
            repo_root=repo_root,
        )
    except ValueError as exc:
        raise SystemExit(f"C4 corpus completion verification failed: {exc}") from exc

    population = _resolve(repo_root, Path(source_job.population_manifest))
    completed_plan = Path(str(completion.get("plan") or "")).resolve()
    source_plan = load_campaign_plan(completed_plan, require_frozen=True)
    if source_plan.purpose != "experience_corpus_build":
        raise SystemExit("C4 corpus source has the wrong plan purpose")

    c4_job = spec.job("c4_retrieval_channels")
    if c4_job.candidate_plan is None:
        raise SystemExit("C4 evaluation candidate is missing")
    c4_template_path = _resolve(repo_root, Path(c4_job.candidate_plan))
    c4_template = load_campaign_plan(c4_template_path, require_frozen=False)
    if source_plan.protocol_sha256 != c4_template.protocol_sha256:
        raise SystemExit("C4 source and evaluation plans bind different code snapshots")

    temporary = output_root.with_name(f".{output_root.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise SystemExit(f"temporary output already exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        corpus_path = temporary / "frozen_c4_experience_corpus.json"
        manifest_path = temporary / "frozen_c4_experience_corpus.manifest.json"
        promotion_path = temporary / "frozen_c4_experience_corpus.promotion_log.json"
        plan_path = temporary / "c4_retrieval_channels.with_experience.candidate.json"

        corpus, manifest = build_frozen_corpus_from_campaigns(
            campaign_root=campaign_root,
            population_manifest=population,
            corpus_id="advisor-development-v1-c4-experience-corpus",
            eligible_arm_ids=("structured_free_parent",),
        )
        atomic_write_json(corpus_path, corpus.model_dump(mode="json"))
        atomic_write_json(manifest_path, manifest)
        atomic_write_json(promotion_path, manifest["promotion_log"])
        bound = bind_c4_experience_corpus(
            plan=c4_template,
            corpus=corpus,
            corpus_path=corpus_path,
            output_plan_path=plan_path,
        )
        atomic_write_json(plan_path, json.loads(bound.model_dump_json()))

        successor = c4_successor_study_spec(
            source=spec,
            c4_candidate=output_root / plan_path.name,
            repo_root=repo_root,
            output_label=output_root.name,
        )
        atomic_write_json(
            temporary / "STUDY_SPEC.candidate.json",
            json.loads(successor.model_dump_json()),
        )
        atomic_write_json(
            temporary / "C4_ASSET_INDEX.json",
            {
                "schema_version": "atsolver-c4-experience-assets-v1",
                "status": "drafts_require_review_binding_approval_and_atomic_freeze",
                "source_study_spec": str(spec_path),
                "source_study_spec_sha256": canonical_sha256(
                    json.loads(spec_path.read_text(encoding="utf-8"))
                ),
                "source_job": source_job.job_id,
                "source_plan_sha256": source_plan.plan_sha256,
                "corpus": corpus_path.name,
                "corpus_sha256": corpus.corpus_sha256,
                "corpus_manifest": manifest_path.name,
                "promotion_log": promotion_path.name,
                "c4_candidate_plan": plan_path.name,
                "successor_study_spec": "STUDY_SPEC.candidate.json",
                "experience_card_count": len(corpus.cards),
                "evaluation_family_overlap_count": 0,
            },
        )
        temporary.replace(output_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "status": "c4_candidates_prepared_not_frozen",
                "output_root": str(output_root),
                "study_spec": str(output_root / "STUDY_SPEC.candidate.json"),
            },
            sort_keys=True,
        )
    )
    return 0


def c4_successor_study_spec(
    *,
    source: FinalStudySpec,
    c4_candidate: Path,
    repo_root: Path,
    output_label: str,
) -> FinalStudySpec:
    jobs = []
    for job in source.jobs:
        if job.job_id == "c4_retrieval_channels":
            jobs.append(
                job.model_copy(
                    update={
                        "candidate_plan": _path_for_spec(c4_candidate, repo_root),
                        "frozen_plan": None,
                        "dependencies": ["c4_experience_corpus"],
                        "blocked_reason": None,
                    }
                )
            )
        else:
            jobs.append(job)
    # Asset promotion advances the manifest, not the study identity.  Changing
    # this value would invalidate every already-complete job marker at resume.
    return source.model_copy(update={"jobs": jobs})


def _resolve(root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _path_for_spec(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    raise SystemExit(main())

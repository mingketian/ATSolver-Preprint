#!/usr/bin/env python3
"""Prepare an RQ2 placebo bank and child plan from its standalone source run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import (
    FinalStudySpec,
    load_final_study_spec,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.placebo_bank import (
    attach_placebos_to_plan,
    build_placebo_bank,
)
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
            "RQ2 asset output already exists; preserve it and choose a new path"
        )

    spec = load_final_study_spec(source_spec_path)
    source_job = spec.job("rq2_feedback_bank_source")
    campaign_root = study_result_root / source_job.job_id / "campaigns"
    if not campaign_root.is_dir():
        raise SystemExit("the standalone RQ2 feedback source job is not complete")
    try:
        completion = load_verified_study_job_completion(
            result_root=study_result_root,
            job=source_job,
            spec=spec,
            repo_root=repo_root,
        )
    except ValueError as exc:
        raise SystemExit(f"RQ2 feedback completion verification failed: {exc}") from exc

    population = _resolve(repo_root, Path(source_job.population_manifest))
    completed_plan = Path(str(completion.get("plan") or "")).resolve()
    loaded_source = load_campaign_plan(completed_plan, require_frozen=True)
    if list(loaded_source.seeds) != spec.provider_repetition_labels:
        raise SystemExit("RQ2 feedback source plan repetition drift")

    rq2_job = spec.job("mechanism_rq2_fixed_parent")
    if rq2_job.candidate_plan is None:
        raise SystemExit("RQ2 child template candidate is missing")
    rq2_template = load_campaign_plan(
        _resolve(repo_root, Path(rq2_job.candidate_plan)),
        require_frozen=False,
    )

    temporary = output_root.with_name(f".{output_root.name}.tmp.{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        bank_path = temporary / "rq2_development_feedback_bank.json"
        plan_path = temporary / "rq2_fixed_parent_with_feedback.candidate.json"
        bank = build_placebo_bank(
            campaign_root=campaign_root,
            bank_id="final-rq2-evaluation-disjoint-feedback-bank-v2",
            population_manifest=population,
        )
        bank_path.write_text(bank.model_dump_json(indent=2) + "\n", encoding="utf-8")
        plan, attached = attach_placebos_to_plan(
            plan=rq2_template,
            bank=bank,
            population_manifest=population,
            bank_path_in_plan=bank_path.name,
        )
        plan_path.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")

        successor = rq2_successor_study_spec(
            source=spec,
            rq2_candidate=output_root / plan_path.name,
            repo_root=repo_root,
            output_label=output_root.name,
        )
        (temporary / "STUDY_SPEC.candidate.json").write_text(
            successor.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        index = {
            "schema_version": "atsolver-rq2-feedback-assets-v2",
            "status": "drafts_require_review_binding_approval_and_atomic_freeze",
            "source_study_spec": str(source_spec_path),
            "source_study_spec_sha256": canonical_sha256(
                json.loads(source_spec_path.read_text(encoding="utf-8"))
            ),
            "source_job": source_job.job_id,
            "source_plan_sha256": loaded_source.plan_sha256,
            "feedback_bank": bank_path.name,
            "feedback_bank_sha256": bank.bank_sha256,
            "rq2_candidate_plan": plan_path.name,
            "attached_workload_count": attached,
            "successor_study_spec": "STUDY_SPEC.candidate.json",
            "rag_dependency": False,
        }
        (temporary / "RQ2_ASSET_INDEX.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "status": "rq2_candidates_prepared_not_frozen",
                "output_root": str(output_root),
                "rag_dependency": False,
            },
            sort_keys=True,
        )
    )
    return 0


def rq2_successor_study_spec(
    *,
    source: FinalStudySpec,
    rq2_candidate: Path,
    repo_root: Path,
    output_label: str,
) -> FinalStudySpec:
    jobs = []
    for job in source.jobs:
        if job.job_id == "mechanism_rq2_fixed_parent":
            jobs.append(
                job.model_copy(
                    update={
                        "candidate_plan": _path_for_spec(rq2_candidate, repo_root),
                        "frozen_plan": None,
                        "dependencies": ["rq2_feedback_bank_source"],
                        "blocked_reason": None,
                    }
                )
            )
        else:
            jobs.append(job)
    # This is a successor manifest for the same registered study, not a new
    # study.  Completion markers written before this checkpoint are bound to
    # ``study_id`` and must remain valid when execution resumes.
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

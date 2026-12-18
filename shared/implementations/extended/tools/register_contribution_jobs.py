#!/usr/bin/env python3
"""Register the C2, C3 and C4 jobs in the study spec.

The advisor sweeps contract parameters rather than search width: the memory cap,
the residual tolerance, the ILU fill level and the right-hand-side count. Those
are the things the contract declares, and sweeping them asks whether the
controller responds to the contract it was given. Search width is fixed at three
by the matched-budget design, and N = 1 already appears in the main ladder as
the one-shot arm, so it needs no separate axis.

Each job here is declared blocked until its plan is generated, the same way the
existing dependent jobs are, so the spec never claims a plan exists before it
does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "study/four_contributions_v3"
POPULATION = f"{BASE}/research_v1.population.candidate.json"


def _job(
    job_id: str,
    stage: str,
    evidence_tier: str,
    plan_stem: str,
    notes: str,
    *,
    dependencies: list[str] | None = None,
    required: bool = False,
) -> dict:
    return {
        "job_id": job_id,
        "stage": stage,
        "evidence_tier": evidence_tier,
        "candidate_plan": None,
        "frozen_plan": None,
        "population_manifest": POPULATION,
        "runner": "formal",
        "dependencies": dependencies or [],
        "blocked_reason": f"requires_generated_{plan_stem}_plan",
        "required_for_primary_claim": required,
        "notes": notes,
    }


NEW_JOBS = [
    # ---- C2: multimodal matrix evidence ------------------------------------
    _job(
        "c2_multimodal_channels",
        "multimodal",
        "confirmatory_mechanism_multimodal",
        "c2_channels",
        (
            "Four input channels over the seven mechanism cases at one-shot "
            "budgets. C sends no pixels, D the two structure views, E the two "
            "signed-magnitude views, G all four. The numeric card and the render "
            "statistics are byte-identical across channels, so the only thing "
            "that varies is pixels and G - C is the visual channel's effect. "
            "D - C and E - C separate structure from magnitude; whether "
            "(D - C) + (E - C) approximates (G - C) says whether they are "
            "complementary or redundant. Render time and image tokens are "
            "charged to the arm that receives them."
        ),
        required=True,
    ),
    # ---- C3: RAM-aware preconditioning -------------------------------------
    _job(
        "c3_memory_cap_sweep",
        "resource_sweep",
        "confirmatory_mechanism_resource_adaptation",
        "c3_memory",
        (
            "Seven mechanism cases at 192, 512 and 4096 MiB, kernel-enforced. "
            "The caps were probed so that at 192 MiB every case keeps one legal "
            "route except helm3d01, where STOP is correct, and at 512 MiB about "
            "half the direct solves fit. 256 MiB is excluded because raefsky3 "
            "peaks at 255 MB and the cap would be decided by sampling noise. "
            "Satisfaction is primary; the mechanism outcome is whether the "
            "selected setup class changes with the cap, because staying feasible "
            "by always taking the cheapest route is not adaptation."
        ),
        required=True,
    ),
    _job(
        "c3_tolerance_sweep",
        "resource_sweep",
        "confirmatory_mechanism_resource_adaptation",
        "c3_tolerance",
        (
            "The same seven cases at 1e-6, 1e-8 and 1e-10 with the cap held at "
            "the confirmatory 1024 MiB. Tolerance and memory are the two axes of "
            "the same question: does the configuration follow the contract."
        ),
    ),
    _job(
        "c3_fill_sweep",
        "resource_sweep",
        "prespecified_diagnostic_model_free",
        "c3_fill",
        (
            "A scripted ILU(k) sweep over fill levels 0, 1, 2 and 4 crossed with "
            "the three tolerances, with no model in the loop. It establishes what "
            "the fill knob actually costs in memory and time, which is the scale "
            "against which any model-chosen fill is read. RCM reordering is on, "
            "HYPRE's default, so turning it off is the model's active choice."
        ),
    ),
    # ---- C4: knowledge and experience --------------------------------------
    _job(
        "c4_retrieval_channels",
        "retrieval",
        "confirmatory_mechanism_retrieval",
        "c4_channels",
        (
            "Four arms: no_rag, knowledge, knowledge_experience, and a "
            "static_text control matched to the median retrieved payload in "
            "length and register. The control is what makes this a claim rather "
            "than a demonstration: without it a benefit cannot be told apart "
            "from a longer prompt, exactly as the RQ2 placebo separates feedback "
            "content from context length. The experience bank excludes every "
            "evaluation matrix and every matrix sharing its family_id. Primary "
            "endpoint is unsuccessful trials before first acceptance."
        ),
        required=True,
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    existing = {job["job_id"] for job in spec["jobs"]}
    added = [job for job in NEW_JOBS if job["job_id"] not in existing]
    if not added:
        print(json.dumps({"status": "already_registered", "jobs": len(spec["jobs"])}))
        return 0

    spec["jobs"].extend(added)
    if not args.dry_run:
        args.spec.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "registered" if not args.dry_run else "dry_run",
                "added": [job["job_id"] for job in added],
                "job_count": len(spec["jobs"]),
                "required_for_primary_claim": sorted(
                    job["job_id"] for job in spec["jobs"] if job["required_for_primary_claim"]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

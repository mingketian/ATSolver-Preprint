#!/usr/bin/env python3
"""Bind a frozen, family-disjoint development corpus into the C4 plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contribution_context import (
    bind_c4_experience_corpus,
)
from agentic_solver.formal_protocol.frozen_memory import load_frozen_corpus
from agentic_solver.formal_protocol.reporting import atomic_write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    plan = load_campaign_plan(args.plan, require_frozen=False)
    corpus = load_frozen_corpus(args.corpus)
    try:
        bound = bind_c4_experience_corpus(
            plan=plan,
            corpus=corpus,
            corpus_path=args.corpus,
            output_plan_path=args.output,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    evaluation_families = {
        value
        for item in plan.workloads
        for value in item.workload.provenance_sha256s
    }
    atomic_write_json(args.output, json.loads(bound.model_dump_json()))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": bound.plan_sha256,
                "corpus_sha256": corpus.corpus_sha256,
                "experience_cards": len(corpus.cards),
                "excluded_evaluation_families": len(evaluation_families),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

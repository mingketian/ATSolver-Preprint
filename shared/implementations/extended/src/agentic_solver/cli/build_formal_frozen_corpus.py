"""Freeze verifier-backed experience cards from a disjoint corpus campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.corpus_builder import build_frozen_corpus_from_campaigns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--corpus-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--promotion-log-output", type=Path)
    parser.add_argument(
        "--eligible-arm-id",
        action="append",
        default=None,
        help=(
            "repeatable source-policy arm; defaults to the final structured policy only"
        ),
    )
    args = parser.parse_args(argv)
    corpus, manifest = build_frozen_corpus_from_campaigns(
        campaign_root=args.campaign_root,
        population_manifest=args.population_manifest,
        corpus_id=args.corpus_id,
        eligible_arm_ids=tuple(args.eligible_arm_id or ["structured_free_parent"]),
    )
    args.corpus_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.corpus_output.write_text(corpus.model_dump_json(indent=2) + "\n", encoding="utf-8")
    args.manifest_output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    promotion_log_output = args.promotion_log_output or args.manifest_output.with_name(
        args.manifest_output.stem + ".promotion_log.json"
    )
    promotion_log_output.parent.mkdir(parents=True, exist_ok=True)
    promotion_log_output.write_text(
        json.dumps(
            {
                "schema_version": "atsolver.rag-promotion-log.v1",
                "corpus_sha256": corpus.corpus_sha256,
                "promotion_policy_version": corpus.promotion_policy_version,
                "rows": manifest["promotion_log"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "corpus": str(args.corpus_output),
                "manifest": str(args.manifest_output),
                "promotion_log": str(promotion_log_output),
                "card_count": len(corpus.cards),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

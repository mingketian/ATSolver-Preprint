"""Build a hash-bound F2 placebo bank from real non-evaluation failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.placebo_bank import build_placebo_bank


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank-id", default="formal-f2-placebo-bank-v1")
    args = parser.parse_args(argv)
    bank = build_placebo_bank(
        campaign_root=args.campaign_root,
        bank_id=args.bank_id,
        population_manifest=args.population_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(bank.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "record_count": len(bank.records), "bank_sha256": bank.bank_sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

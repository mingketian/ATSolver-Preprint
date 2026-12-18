"""Attach disjoint real-execution placebo records to an evaluation plan candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.placebo_bank import FrozenPlaceboBank, attach_placebos_to_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--placebo-bank", type=Path, required=True)
    parser.add_argument("--population-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank-path-in-plan")
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=False)
    bank = FrozenPlaceboBank.model_validate_json(args.placebo_bank.read_text(encoding="utf-8"))
    try:
        result, attached = attach_placebos_to_plan(
            plan=plan,
            bank=bank,
            population_manifest=args.population_manifest,
            bank_path_in_plan=args.bank_path_in_plan,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "attached": attached, "plan_sha256": result.plan_sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

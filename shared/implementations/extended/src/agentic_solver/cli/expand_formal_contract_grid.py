"""Expand a draft campaign candidate over calibrated tolerance/RAM/time conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contract_grid import expand_plan_over_contract_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol-sha256",
        help="Bind the expanded candidate to a reviewed implementation snapshot.",
    )
    parser.add_argument(
        "--provider-plan",
        type=Path,
        help="Copy the hash-valid provider transport/pricing settings from another candidate plan.",
    )
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=False)
    provider = (
        load_campaign_plan(args.provider_plan, require_frozen=False).provider
        if args.provider_plan is not None
        else plan.provider
    )
    if args.protocol_sha256 is not None and (
        len(args.protocol_sha256) != 64
        or any(char not in "0123456789abcdef" for char in args.protocol_sha256)
    ):
        raise SystemExit("--protocol-sha256 must be a lowercase SHA-256 hex digest")
    plan = plan.model_copy(
        update={
            "protocol_sha256": args.protocol_sha256 or plan.protocol_sha256,
            "provider": provider,
            "plan_sha256": None,
        }
    )
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    expanded = expand_plan_over_contract_grid(plan=plan, calibration=calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(expanded.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "source_workloads": len(plan.workloads),
                "expanded_workloads": len(expanded.workloads),
                "plan_sha256": expanded.plan_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

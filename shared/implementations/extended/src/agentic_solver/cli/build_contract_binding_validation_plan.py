"""Expand a disjoint development pilot over frozen candidate resource conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.contract_grid import expand_development_binding_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=False)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    expanded = expand_development_binding_plan(plan=plan, calibration=calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(expanded.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "workload_count": len(expanded.workloads), "plan_sha256": expanded.plan_sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

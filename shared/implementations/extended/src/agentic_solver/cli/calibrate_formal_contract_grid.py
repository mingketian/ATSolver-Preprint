"""Calibrate reviewable RAM/time contract candidates from development-only runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.contract_calibration import calibrate_contract_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-quantile", type=float, default=0.4)
    parser.add_argument("--memory-strict-quantile", type=float)
    parser.add_argument("--time-strict-quantile", type=float)
    parser.add_argument("--relaxed-margin", type=float, default=0.1)
    parser.add_argument("--minimum-accepted-executions", type=int, default=8)
    parser.add_argument("--retiming-summary", type=Path, required=True)
    parser.add_argument("--minimum-retiming-groups", type=int, default=8)
    args = parser.parse_args(argv)
    payload = calibrate_contract_grid(
        campaign_root=args.campaign_root,
        strict_quantile=args.strict_quantile,
        memory_strict_quantile=args.memory_strict_quantile,
        time_strict_quantile=args.time_strict_quantile,
        relaxed_margin=args.relaxed_margin,
        minimum_accepted_executions=args.minimum_accepted_executions,
        retiming_summary=args.retiming_summary,
        minimum_retiming_groups=args.minimum_retiming_groups,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": payload["status"],
                "accepted_memory_observations": payload["memory_axis_bytes"]["observation_count"],
                "accepted_time_observations": payload["per_action_time_axis_sec"]["observation_count"],
                "freeze_blockers": payload["freeze_blockers"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["status"] == "ready_for_review" else 2


if __name__ == "__main__":
    raise SystemExit(main())

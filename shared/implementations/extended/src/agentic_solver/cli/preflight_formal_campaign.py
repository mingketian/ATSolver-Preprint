"""Run fail-closed pilot or formal campaign preflight without provider calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.preflight import audit_campaign_preflight


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("pilot", "calibration", "corpus", "formal"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-missing-live-key", action="store_true")
    args = parser.parse_args(argv)
    report = audit_campaign_preflight(
        repo_root=args.repo_root,
        plan_path=args.plan,
        population_path=args.population,
        mode=args.mode,
        require_live_key=not args.allow_missing_live_key,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "mode", "passed", "total")}, sort_keys=True))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

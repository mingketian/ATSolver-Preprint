"""Audit disjoint development evidence for calibrated RAM/time binding rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.contract_binding import audit_contract_binding


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--calibration-campaign-root", type=Path, required=True)
    parser.add_argument("--validation-campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-axis-executions", type=int, default=8)
    parser.add_argument("--maximum-relaxed-rejection-rate", type=float, default=0.2)
    args = parser.parse_args(argv)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    payload = audit_contract_binding(
        calibration=calibration,
        calibration_campaign_root=args.calibration_campaign_root,
        validation_campaign_root=args.validation_campaign_root,
        minimum_axis_executions=args.minimum_axis_executions,
        maximum_relaxed_rejection_rate=args.maximum_relaxed_rejection_rate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": payload["status"], "audit_sha256": payload["audit_sha256"]}, sort_keys=True))
    return 0 if payload["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

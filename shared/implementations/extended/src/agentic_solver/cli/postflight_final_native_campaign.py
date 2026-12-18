"""Audit a completed final-native campaign and its aggregate artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.postflight import audit_final_native_campaign_tree
from agentic_solver.formal_protocol.reporting import atomic_write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--campaigns", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_final_native_campaign_tree(
        plan_path=args.plan,
        campaigns_dir=args.campaigns,
        aggregate_dir=args.aggregate,
        repo_root=args.repo_root,
    )
    atomic_write_json(args.output, payload)
    print(json.dumps({"output": str(args.output), "status": payload["status"]}))
    return 0 if payload["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

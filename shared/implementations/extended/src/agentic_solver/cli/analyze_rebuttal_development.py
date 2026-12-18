"""Offline Task 03/04 development evidence and preparation-cost analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.rebuttal_development_costs import (
    analyze_development_reuse,
    audit_development_evidence,
    export_development_evidence,
    prepare_development_ledger,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Audit raw development campaigns and export an allowlisted portable record")
    export.add_argument("--campaign-root", type=Path, required=True)
    export.add_argument("--source-plan", type=Path, required=True)
    audit = commands.add_parser("audit", help="Audit portable export against frozen bundle")
    audit.add_argument("--evidence", type=Path, required=True)
    template = commands.add_parser("ledger-template", help="Bind a pending one-time development ledger to actual matched results")
    reuse = commands.add_parser("reuse", help="Analyze complete preparation plus finite ordered target service costs")
    for command in (template, reuse):
        command.add_argument("--matched-input", type=Path, required=True)
        command.add_argument("--evidence", type=Path, required=True)
    reuse.add_argument("--ledger", type=Path, required=True)
    for command in (export, audit, template, reuse):
        command.add_argument("--bundle", type=Path, default=Path("configs/rebuttal/rq3_m_control_bundle.json"))
        command.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export_development_evidence(args.campaign_root, args.source_plan, args.bundle)
    elif args.command == "audit":
        result = audit_development_evidence(json.loads(args.evidence.read_text(encoding="utf-8")), args.bundle)
    elif args.command == "ledger-template":
        result = prepare_development_ledger(args.matched_input, args.evidence, args.bundle)
    else:
        result = analyze_development_reuse(args.matched_input, args.ledger, args.evidence, args.bundle)
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(output)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

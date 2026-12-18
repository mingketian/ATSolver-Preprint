"""Audit the formal benchmark population and complete mandatory comparison design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.benchmark_audit import (
    audit_benchmark_design,
    render_benchmark_audit_markdown,
)
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--suitesparse-selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = audit_benchmark_design(
        population=json.loads(args.population.read_text(encoding="utf-8")),
        plan=load_campaign_plan(args.plan, require_frozen=False),
        suitesparse_selection=json.loads(args.suitesparse_selection.read_text(encoding="utf-8")),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "formal_benchmark_design_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "FORMAL_BENCHMARK_DESIGN_AUDIT.md").write_text(
        render_benchmark_audit_markdown(payload), encoding="utf-8"
    )
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

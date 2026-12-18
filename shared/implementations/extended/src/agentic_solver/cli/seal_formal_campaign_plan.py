"""Seal the final executable campaign plan against all approved protocol artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.plan_sealing import seal_campaign_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rq4-corpus", type=Path)
    parser.add_argument("--f2-placebo-bank", type=Path)
    parser.add_argument("--rq3-m-control-bundle", type=Path)
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=False)
    names = (
        "population_manifest",
        "contract_grid",
        "action_registry",
        "verifier_protocol",
        "arm_assignments",
        "lifecycle_protocol",
        "analysis_plan",
        "cost_upper_bound",
        "approval_record",
    )
    artifacts = {
        name: json.loads((args.protocol_dir / f"{name}.json").read_text(encoding="utf-8"))
        for name in names
    }
    try:
        sealed = seal_campaign_plan(
            plan=plan,
            artifacts=artifacts,
            output_path=args.output,
            rq4_corpus_path=args.rq4_corpus,
            f2_placebo_bank_path=args.f2_placebo_bank,
            rq3_m_control_bundle_path=args.rq3_m_control_bundle,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    atomic_write_json(args.output, sealed.model_dump(mode="json"))
    print(json.dumps({"output": str(args.output), "plan_sha256": sealed.plan_sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

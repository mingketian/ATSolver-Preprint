"""Create an explicit human-approval record for one exact formal freeze scope."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.cli.freeze_formal_protocol import PROMOTED_CANDIDATES
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-plan", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--binding-audit", type=Path, required=True)
    parser.add_argument("--cost-upper-bound", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--approved-at-utc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    plan = load_campaign_plan(args.evaluation_plan, require_frozen=False)
    population = _load(args.population)
    calibration = _load(args.calibration)
    binding = _load(args.binding_audit)
    cost = _load(args.cost_upper_bound)
    protocol_candidates = {
        name: _load(args.candidate_dir / filename)
        for name, filename in PROMOTED_CANDIDATES.items()
    }
    scope = {
        "evaluation_plan_sha256": plan.plan_sha256,
        "protocol_implementation_sha256": args.protocol_sha256,
        "population_candidate_sha256": population.get("candidate_sha256"),
        "calibration_candidate_sha256": calibration.get("candidate_sha256"),
        "contract_binding_audit_sha256": binding.get("audit_sha256"),
        "cost_upper_bound_candidate_sha256": cost.get("candidate_sha256"),
        "protocol_candidate_sha256s": {
            name: payload.get("candidate_sha256")
            for name, payload in sorted(protocol_candidates.items())
        },
    }
    scope["approval_scope_sha256"] = canonical_sha256(scope)
    payload = {
        "schema_version": "atsolver-formal-human-approval-v1",
        "status": "ready_for_review",
        "decision": "approved",
        "approved_by": args.approved_by,
        "approved_at_utc": args.approved_at_utc,
        "approved_plan_sha256": plan.plan_sha256,
        "approved_protocol_sha256": args.protocol_sha256,
        "approved_cost_candidate_sha256": cost.get("candidate_sha256"),
        "approved_scope": scope,
        "post_hoc_changes_forbidden": True,
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "candidate_sha256": payload["candidate_sha256"]}))
    return 0


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())

"""Count assigned provider calls and trusted work before a formal campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.cost_estimator import (
    build_cost_upper_bound_candidate,
    estimate_campaign_cost,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument(
        "--assumed-input-tokens-per-provider-call",
        type=int,
        help=(
            "When set, emit a self-hashed review candidate for the formal provider-cost "
            "upper bound instead of an unsealed descriptive estimate."
        ),
    )
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=not args.allow_draft)
    estimate = (
        build_cost_upper_bound_candidate(
            plan,
            assumed_input_tokens_per_provider_call=(
                args.assumed_input_tokens_per_provider_call
            ),
        )
        if args.assumed_input_tokens_per_provider_call is not None
        else estimate_campaign_cost(plan)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(estimate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(estimate, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

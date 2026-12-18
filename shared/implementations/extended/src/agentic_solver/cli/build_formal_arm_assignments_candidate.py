"""Build arm assignments that exactly match one campaign plan's model, seeds, and horizon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.registry import default_formal_arms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_campaign_plan(args.plan, require_frozen=False)
    arms = default_formal_arms(
        model_id=plan.provider.model_id,
        seeds=plan.seeds,
        horizon=plan.horizon,
        temperature=plan.provider.temperature,
        rq1_arms=plan.rq1_arms,
        best_of_n_width=plan.best_of_n_width,
        seeded_repair_protocol=plan.seeded_repair_protocol,
        include_seeded_atsolver=bool(
            plan.evaluation_panel.get("include_seeded_atsolver", False)
        ),
    )
    payload = {
        "status": "ready_for_review",
        "source_plan_sha256": plan.plan_sha256,
        "model_id": plan.provider.model_id,
        "provider_transport": plan.provider.transport,
        "temperature": plan.provider.temperature,
        "max_completion_tokens": plan.provider.max_completion_tokens,
        "provider_timeout_sec": plan.provider.timeout_sec,
        "provider_pricing": {
            "input_price_per_million_usd": plan.provider.input_price_per_million_usd,
            "output_price_per_million_usd": plan.provider.output_price_per_million_usd,
            "cache_read_price_per_million_usd": plan.provider.cache_read_price_per_million_usd,
            "cache_creation_price_per_million_usd": plan.provider.cache_creation_price_per_million_usd,
            "pricing_source": plan.provider.pricing_source,
        },
        "horizon": plan.horizon,
        "best_of_n_width": plan.best_of_n_width,
        "seeded_repair_protocol": plan.seeded_repair_protocol.model_dump(mode="json"),
        "rq1_arms": plan.rq1_arms,
        "registered_repetitions": plan.seeds,
        "registered_control_seeds": plan.seeds,
        "provider_request_seed_supported": plan.provider.request_seed_supported,
        "arms": [arm.model_dump(mode="json") for arm in arms],
        "arm_count": len(arms),
        "freeze_blockers": [
            "teacher approval of matched arms, provider settings, horizons, stopping, and visibility"
        ],
    }
    payload["candidate_sha256"] = canonical_sha256(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "arm_count": len(arms),
                "candidate_sha256": payload["candidate_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

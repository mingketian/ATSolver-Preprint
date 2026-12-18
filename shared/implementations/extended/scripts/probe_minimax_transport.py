#!/usr/bin/env python3
"""Probe the exact MiniMax Python transport without exposing credentials or text."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agentic_solver.config import enable_live_api_for_process, minimax_api_key
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.providers.minimax_m3 import MiniMaxChatClient, MiniMaxProviderError
from agentic_solver.providers.schemas import ChatMessage


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--delay-sec", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.attempts < 1:
        raise SystemExit("--attempts must be positive")

    plan = load_campaign_plan(args.plan, require_frozen=False)
    if plan.provider.provider != "minimax":
        raise SystemExit("transport probe requires a MiniMax plan")
    key = minimax_api_key()
    if not key:
        raise SystemExit("MiniMax key is absent; no probe call was made")
    enable_live_api_for_process()
    client = MiniMaxChatClient(
        api_key=key,
        model=plan.provider.model_id,
        transport=plan.provider.transport,
        timeout_sec=plan.provider.timeout_sec,
        temperature=plan.provider.temperature,
        max_completion_tokens=min(64, plan.provider.max_completion_tokens),
        input_price_per_million_usd=plan.provider.input_price_per_million_usd,
        output_price_per_million_usd=plan.provider.output_price_per_million_usd,
        cache_read_price_per_million_usd=plan.provider.cache_read_price_per_million_usd,
        cache_creation_price_per_million_usd=plan.provider.cache_creation_price_per_million_usd,
        pricing_source=plan.provider.pricing_source,
    )
    records: list[dict] = []
    for attempt_index in range(args.attempts):
        try:
            completion = client.create_chat_completion(
                [ChatMessage(role="user", content="Reply with the single token OK.")]
            )
            trace = completion.trace
        except MiniMaxProviderError as exc:
            trace = exc.trace
        transport_healthy = trace.http_status == 200
        records.append(
            {
                "attempt_index": attempt_index,
                "transport_healthy": transport_healthy,
                "status": trace.status,
                "http_status": trace.http_status,
                "error_type": trace.error_type,
                "error_message": trace.error_message,
                "latency_sec": trace.latency_sec,
                "prompt_tokens": trace.prompt_tokens,
                "completion_tokens": trace.completion_tokens,
                "provider_cost_usd": trace.provider_cost_usd,
            }
        )
        if attempt_index + 1 < args.attempts:
            time.sleep(args.delay_sec)

    payload = {
        "schema_version": "minimax-transport-probe-v1",
        "plan_sha256": plan.plan_sha256,
        "protocol_sha256": plan.protocol_sha256,
        "api_key_recorded": False,
        "attempts": records,
        "transport_healthy": all(row["transport_healthy"] for row in records),
    }
    _atomic_json(args.output, payload)
    print(json.dumps({"output": str(args.output), "transport_healthy": payload["transport_healthy"]}))
    return 0 if payload["transport_healthy"] else 75


if __name__ == "__main__":
    raise SystemExit(main())

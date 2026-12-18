"""The Anthropic and OpenAI clients, and the accounting the ledger depends on.

Three properties matter more than transport details here:

* a client must refuse to reach the network without both a key and an explicit
  live-API opt-in, so no campaign can spend budget by accident;
* token and cost accounting must round-trip exactly. Each vendor reports usage
  in its own convention -- Anthropic keeps cache reads outside ``input_tokens``
  and folds thinking into ``output_tokens``; OpenAI nests cached tokens inside
  ``prompt_tokens`` and reasoning tokens inside ``completion_tokens``. A client
  that passed those through unnormalized would silently mis-bill, and the
  budget gate reads these numbers;
* the current reasoning models reject temperature, so the frozen decoding
  setting is an effort level. A plan that still carries a temperature must be
  rejected at construction rather than at the first paid call.
"""

from __future__ import annotations

import json

import pytest

from agentic_solver.config import live_provider_authorization
from agentic_solver.formal_protocol.schemas import FormalProviderPlan
from agentic_solver.providers.anthropic_chat import (
    AnthropicChatClient,
    AnthropicProviderError,
)
from agentic_solver.providers.anthropic_chat import _extract_usage as anthropic_usage
from agentic_solver.providers.openai_chat import OpenAIChatClient, OpenAIProviderError
from agentic_solver.providers.openai_chat import _extract_usage as openai_usage
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ChatMessage

MESSAGES = [
    ChatMessage(role="system", content="authority rules"),
    ChatMessage(role="user", content="numeric workload card"),
]
TOOLS = [
    {
        "name": "submit_action",
        "description": "one typed action",
        "input_schema": {
            "type": "object",
            "properties": {"solver": {"type": "string"}},
            "required": ["solver"],
            "additionalProperties": False,
        },
    }
]


def _anthropic(**overrides) -> AnthropicChatClient:
    kwargs = dict(
        model="claude-sonnet-5",
        temperature=None,
        max_output_tokens=1800,
        timeout_sec=90.0,
        retry_policy=ProviderRetryPolicy(),
        effort="medium",
        input_price_per_million_usd=2.0,
        output_price_per_million_usd=10.0,
        pricing_source="anthropic-list-2026-09",
    )
    kwargs.update(overrides)
    return AnthropicChatClient(**kwargs)


def _openai(**overrides) -> OpenAIChatClient:
    kwargs = dict(
        model="gpt-5.6-terra",
        temperature=None,
        max_output_tokens=1800,
        timeout_sec=90.0,
        retry_policy=ProviderRetryPolicy(),
        reasoning_effort="medium",
        input_price_per_million_usd=2.0,
        output_price_per_million_usd=12.0,
        pricing_source="openai-list-2026-09",
    )
    kwargs.update(overrides)
    return OpenAIChatClient(**kwargs)


def test_reasoning_models_reject_temperature_and_require_frozen_effort():
    with pytest.raises(ValueError):
        _anthropic(temperature=0.0)
    with pytest.raises(ValueError):
        _anthropic(effort=None)
    with pytest.raises(ValueError):
        _openai(temperature=0.0)
    with pytest.raises(ValueError):
        _openai(reasoning_effort=None)


def test_clients_refuse_to_call_without_key_and_opt_in(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AGENTIC_SOLVER_ALLOW_LIVE_API"):
        monkeypatch.delenv(name, raising=False)
    assert not live_provider_authorization("anthropic").authorized
    assert not live_provider_authorization("openai").authorized
    with pytest.raises(AnthropicProviderError) as anthropic_error:
        _anthropic().create_chat_completion(MESSAGES)
    assert anthropic_error.value.trace.status == "skipped_missing_api_key"
    with pytest.raises(OpenAIProviderError) as openai_error:
        _openai().create_chat_completion(MESSAGES)
    assert openai_error.value.trace.status == "skipped_missing_api_key"

    # A key alone is not authorization: the live-API opt-in is a separate gate.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert not live_provider_authorization("anthropic").authorized
    with pytest.raises(AnthropicProviderError) as gated:
        _anthropic().create_chat_completion(MESSAGES)
    assert gated.value.trace.status == "skipped_live_api_disabled"


def test_anthropic_usage_keeps_cache_reads_out_of_standard_input():
    body = json.dumps(
        {
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": "submit_action", "input": {}}],
            "usage": {
                "input_tokens": 17_000,
                "output_tokens": 600,
                "cache_read_input_tokens": 3_000,
                "cache_creation_input_tokens": 0,
            },
        }
    )
    usage = anthropic_usage(body)
    assert usage["prompt_tokens"] == 17_000
    assert usage["cache_read_input_tokens"] == 3_000
    assert usage["completion_tokens"] == 600
    # Anthropic does not report thinking separately; it is already inside
    # output_tokens, so claiming a reasoning count would double-charge it.
    assert usage["reasoning_tokens"] is None
    client = _anthropic(
        cache_read_price_per_million_usd=0.20,
        cache_creation_price_per_million_usd=2.50,
    )
    expected = (17_000 * 2.0 + 3_000 * 0.20 + 600 * 10.0) / 1_000_000.0
    assert client._provider_cost(usage) == pytest.approx(expected)


def test_openai_usage_unnests_cached_and_reasoning_tokens():
    body = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "submit_action",
                                    "arguments": '{"solver":"gmres"}',
                                }
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 20_000,
                "completion_tokens": 4_600,
                "total_tokens": 24_600,
                "prompt_tokens_details": {"cached_tokens": 3_000},
                "completion_tokens_details": {"reasoning_tokens": 4_000},
            },
        }
    )
    usage = openai_usage(body)
    # cached_tokens arrive inside prompt_tokens and reasoning inside
    # completion_tokens; both are lifted out so the shared cost helper charges
    # each exactly once at its own rate.
    assert usage["prompt_tokens"] == 17_000
    assert usage["cache_read_input_tokens"] == 3_000
    assert usage["completion_tokens"] == 600
    assert usage["reasoning_tokens"] == 4_000
    client = _openai(cache_read_price_per_million_usd=0.20)
    expected = (17_000 * 2.0 + 3_000 * 0.20 + 4_600 * 12.0) / 1_000_000.0
    assert client._provider_cost(usage) == pytest.approx(expected)


def test_unpriced_plans_report_unknown_cost_rather_than_zero():
    usage = {"prompt_tokens": 1_000, "completion_tokens": 10, "reasoning_tokens": None}
    unpriced = _anthropic(
        input_price_per_million_usd=None,
        output_price_per_million_usd=None,
        pricing_source=None,
    )
    assert unpriced._provider_cost(usage) is None


def test_payloads_force_exactly_one_typed_action():
    anthropic_payload = _anthropic()._request_payload(MESSAGES, response_tools=TOOLS)
    assert anthropic_payload["tool_choice"] == {
        "type": "tool",
        "name": "submit_action",
        "disable_parallel_tool_use": True,
    }
    assert anthropic_payload["output_config"] == {"effort": "medium"}
    # The canonical action schema is a top-level oneOf with optional branch
    # parameters, which strict mode rejects. Sending strict would turn a model
    # mistake into an HTTP 400 infrastructure failure instead of the charged
    # policy failure the protocol wants to measure.
    assert "strict" not in anthropic_payload["tools"][0]
    assert "temperature" not in anthropic_payload
    assert anthropic_payload["system"] == "authority rules"

    openai_payload = _openai()._request_payload(MESSAGES, response_tools=TOOLS)
    assert openai_payload["tool_choice"] == {
        "type": "function",
        "function": {"name": "submit_action"},
    }
    assert openai_payload["parallel_tool_calls"] is False
    assert "strict" not in openai_payload["tools"][0]["function"]
    assert openai_payload["reasoning_effort"] == "medium"
    assert "temperature" not in openai_payload


def test_frozen_plan_rejects_unfrozen_decoding_settings():
    ok = FormalProviderPlan(
        provider="anthropic",
        model_id="claude-sonnet-5",
        transport="anthropic_messages",
        temperature=None,
        effort="medium",
        input_price_per_million_usd=2.0,
        output_price_per_million_usd=10.0,
        pricing_source="anthropic-list-2026-09",
    )
    assert ok.effort == "medium"
    with pytest.raises(ValueError):
        FormalProviderPlan(
            provider="anthropic",
            model_id="claude-sonnet-5",
            transport="anthropic_messages",
            temperature=0.0,
            effort="medium",
        )
    with pytest.raises(ValueError):
        FormalProviderPlan(
            provider="openai",
            model_id="gpt-5.6-terra",
            transport="openai_chat",
            temperature=None,
        )
    # MiniMax legitimately speaks the Anthropic-compatible transport, so the
    # transport alone must not be treated as proof of a first-party provider.
    FormalProviderPlan(
        provider="minimax",
        model_id="MiniMax-M2.7",
        transport="anthropic_messages",
        temperature=0.5,
    )

from agentic_solver.config import live_provider_authorization, load_provider_settings
import json

import pytest

from agentic_solver.providers.minimax_m3 import (
    MiniMaxChatClient,
    MiniMaxProviderError,
    _extract_completion_metadata,
    _extract_content,
    _extract_usage,
)
from agentic_solver.providers.schemas import ChatMessage


def test_minimax_settings_and_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("MINIMAX_IO_API_KEY", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("AGENTIC_SOLVER_ALLOW_LIVE_API", raising=False)

    settings = load_provider_settings("minimax")
    auth = live_provider_authorization("minimax")

    assert settings.provider == "minimax"
    assert settings.model == "MiniMax-M2.7"
    assert settings.base_url == "https://api.minimax.io/v1"
    assert auth.skip_status == "skipped_missing_api_key"


def test_minimax_legacy_api_key_alias_is_supported(monkeypatch) -> None:
    monkeypatch.delenv("MINIMAX_IO_API_KEY", raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", "test-key-that-must-not-be-used")
    monkeypatch.delenv("AGENTIC_SOLVER_ALLOW_LIVE_API", raising=False)

    settings = load_provider_settings("minimax")
    auth = live_provider_authorization("minimax")

    assert settings.api_key_present is True
    assert auth.api_key_present is True
    assert auth.skip_status == "skipped_live_api_disabled"


def test_minimax_client_requires_live_authorization(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_IO_API_KEY", "test-key-that-must-not-be-used")
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("AGENTIC_SOLVER_ALLOW_LIVE_API", raising=False)
    client = MiniMaxChatClient(api_key="test-key-that-must-not-be-used")

    try:
        client.create_chat_completion([ChatMessage(role="user", content="Return JSON.")])
    except MiniMaxProviderError as exc:
        assert exc.trace.provider == "minimax"
        assert exc.trace.status == "skipped_live_api_disabled"
    else:
        raise AssertionError("MiniMax client must fail closed when live API is not authorized")


def test_minimax_client_rejects_documented_invalid_zero_temperature() -> None:
    try:
        MiniMaxChatClient(api_key="test-key-that-must-not-be-used", temperature=0.0)
    except ValueError as exc:
        assert "0 < temperature <= 1" in str(exc)
    else:
        raise AssertionError("MiniMax client must enforce the documented temperature range")


def test_minimax_anthropic_transport_builds_separated_system_request() -> None:
    response_tool = {
        "name": "submit_solver_decision",
        "description": "Submit one decision.",
        "input_schema": {"type": "object"},
    }
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        transport="anthropic_messages",
        max_completion_tokens=4096,
        response_tool=response_tool,
    )
    payload, headers = client._request_payload(
        [
            ChatMessage(role="system", content="Return one action."),
            ChatMessage(role="user", content='{"matrix":{"shape":[4,4]}}'),
        ]
    )

    assert client.endpoint == "https://api.minimax.io/anthropic/v1/messages"
    assert payload["system"] == "Return one action."
    assert payload["messages"] == [
        {"role": "user", "content": '{"matrix":{"shape":[4,4]}}'}
    ]
    assert payload["max_tokens"] == 4096
    assert payload["tools"] == [response_tool]
    assert payload["tool_choice"] == {
        "type": "tool",
        "name": "submit_solver_decision",
    }
    assert "Authorization" not in headers
    assert headers["X-Api-Key"] == "test-key-that-must-not-be-used"


def test_minimax_anthropic_transport_forces_exactly_one_of_multiple_tools() -> None:
    tools = [
        {"name": "candidate_tool_a", "input_schema": {"type": "object"}},
        {"name": "candidate_tool_b", "input_schema": {"type": "object"}},
    ]
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        transport="anthropic_messages",
        response_tools=tools,
    )

    payload, _ = client._request_payload([ChatMessage(role="user", content="Choose once.")])

    assert payload["tools"] == tools
    assert payload["tool_choice"] == {
        "type": "any",
        "disable_parallel_tool_use": True,
    }


def test_minimax_request_scoped_tools_do_not_use_mutable_client_configuration() -> None:
    configured = [
        {"name": "configured_for_other_workload", "input_schema": {"type": "object"}}
    ]
    request_scoped = [
        {"name": "request_scoped_tool_a", "input_schema": {"type": "object"}},
        {"name": "request_scoped_tool_b", "input_schema": {"type": "object"}},
    ]
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        transport="anthropic_messages",
        response_tools=configured,
    )

    payload, _ = client._request_payload(
        [ChatMessage(role="user", content="Choose once.")],
        response_tools=request_scoped,
    )

    assert payload["tools"] == request_scoped
    assert client.response_tools == configured


def test_minimax_anthropic_response_uses_text_not_thinking() -> None:
    body = json.dumps(
        {
            "content": [
                {"type": "thinking", "thinking": "private reasoning"},
                {
                    "type": "text",
                    "text": '{"kind":"stop","action":null,"lifecycle":null}',
                },
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 250},
        }
    )

    assert _extract_content(body, transport="anthropic_messages") == (
        '{"kind":"stop","action":null,"lifecycle":null}'
    )
    assert _extract_usage(body, transport="anthropic_messages") == {
        "prompt_tokens": 100,
        "uncached_input_tokens": 100,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "completion_tokens": 250,
        "reasoning_tokens": None,
        "total_tokens": 350,
    }
    assert _extract_completion_metadata(body, transport="anthropic_messages") == {
        "finish_reason": "end_turn"
    }


def test_minimax_openai_response_records_reasoning_tokens_and_length() -> None:
    body = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"role": "assistant", "reasoning_content": "truncated"},
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 1800,
                "total_tokens": 1820,
                "completion_tokens_details": {"reasoning_tokens": 1800},
            },
        }
    )

    assert _extract_usage(body) == {
        "prompt_tokens": 20,
        "uncached_input_tokens": 20,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "completion_tokens": 1800,
        "reasoning_tokens": 1800,
        "total_tokens": 1820,
    }
    assert _extract_completion_metadata(body) == {"finish_reason": "length"}


def test_minimax_anthropic_tool_call_is_projected_to_plain_json() -> None:
    body = json.dumps(
        {
            "content": [
                {"type": "thinking", "thinking": "private reasoning"},
                {
                    "type": "tool_use",
                    "name": "submit_solver_decision",
                    "id": "tool-1",
                    "input": {"kind": "stop", "action": None, "lifecycle": None},
                },
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 171,
                "cache_read_input_tokens": 1787,
                "cache_creation_input_tokens": 0,
                "output_tokens": 800,
            },
        }
    )

    assert json.loads(
        _extract_content(
            body,
            transport="anthropic_messages",
            expected_tool_name="submit_solver_decision",
        )
    ) == {"kind": "stop", "action": None, "lifecycle": None}
    assert _extract_usage(body, transport="anthropic_messages") == {
        "prompt_tokens": 1958,
        "uncached_input_tokens": 171,
        "cache_read_input_tokens": 1787,
        "cache_creation_input_tokens": 0,
        "completion_tokens": 800,
        "reasoning_tokens": None,
        "total_tokens": 2758,
    }


def test_minimax_anthropic_tool_adapter_is_applied_before_parsing() -> None:
    body = json.dumps(
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "submit_solver_decision",
                    "id": "tool-1",
                    "input": {"kind": "stop"},
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )

    content = _extract_content(
        body,
        transport="anthropic_messages",
        expected_tool_name="submit_solver_decision",
        tool_input_adapter=lambda value: {
            "kind": value["kind"],
            "action": None,
            "lifecycle": None,
        },
    )

    assert json.loads(content) == {"kind": "stop", "action": None, "lifecycle": None}


def test_minimax_anthropic_stable_tool_adapter_receives_payload() -> None:
    body = json.dumps(
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "submit_solver_decision",
                    "id": "tool-1",
                    "input": {"superlu_equilibration": True},
                }
            ]
        }
    )

    content = _extract_content(
        body,
        transport="anthropic_messages",
        expected_tool_names={"submit_solver_decision"},
        tool_call_adapter=lambda name, value: {
            "selected_tool": name,
            "equilibration": value["superlu_equilibration"],
        },
    )

    assert json.loads(content) == {
        "selected_tool": "submit_solver_decision",
        "equilibration": True,
    }


def test_minimax_anthropic_parallel_tool_calls_fail_closed() -> None:
    body = json.dumps(
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "submit_solver_decision",
                    "input": {"kind": "stop"},
                },
                {
                    "type": "tool_use",
                    "name": "submit_solver_decision",
                    "input": {"kind": "stop"},
                },
            ]
        }
    )

    with pytest.raises(ValueError, match="exactly one expected tool call"):
        _extract_content(
            body,
            transport="anthropic_messages",
            expected_tool_names={"submit_solver_decision"},
        )


def test_minimax_anthropic_tool_mismatch_reports_only_safe_shape_metadata() -> None:
    body = json.dumps(
        {
            "content": [
                {
                    "type": "tool_use",
                    "name": "unexpected_public_tool_name",
                    "input": "not-an-object",
                }
            ]
        }
    )

    with pytest.raises(ValueError) as exc_info:
        _extract_content(
            body,
            transport="anthropic_messages",
            expected_tool_names={"declared_safe_tool"},
        )

    message = str(exc_info.value)
    assert "unexpected_public_tool_name" in message
    assert "input_type': 'str'" in message
    assert "not-an-object" not in message

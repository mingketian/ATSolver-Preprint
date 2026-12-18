"""Provider requests must leave native solver selection to the model."""
from __future__ import annotations

import json
import urllib.request

import pytest

from agentic_solver.providers.anthropic_chat import AnthropicChatClient
from agentic_solver.providers.openai_chat import OpenAIChatClient
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ChatMessage

TOOLS = [
    {"name": name, "description": "native solver branch", "input_schema": {
        "type": "object", "properties": {}, "additionalProperties": False,
    }}
    for name in ("submit_native_hypre_bicgstab_amg", "submit_native_hypre_fgmres_ilu")
]
MESSAGES = [ChatMessage(role="user", content="Select one legal solver branch.")]


def client_for(provider, *, model=None):
    common = dict(temperature=None, max_output_tokens=1800, timeout_sec=5.0,
                  retry_policy=ProviderRetryPolicy(max_attempts=1))
    if provider == "anthropic":
        return AnthropicChatClient(model=model or "claude-sonnet-5", effort="medium", **common)
    return OpenAIChatClient(model=model or "gpt-5.6-terra", reasoning_effort="medium", **common)


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_multiple_native_tools_do_not_force_the_first_branch(provider):
    payload = client_for(provider)._request_payload(MESSAGES, response_tools=TOOLS)
    if provider == "anthropic":
        assert payload["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    else:
        assert payload["tool_choice"] == "required"
        assert payload["parallel_tool_calls"] is False


@pytest.mark.parametrize("model", ["claude-fable-5-1", "claude-mythos-5-1"])
@pytest.mark.parametrize("tool_count", [1, 2])
def test_models_without_forced_tool_support_use_auto(model, tool_count):
    payload = client_for("anthropic", model=model)._request_payload(MESSAGES, response_tools=TOOLS[:tool_count])
    assert payload["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert payload["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_http_round_trip_accepts_the_selected_nonfirst_branch(monkeypatch, provider):
    monkeypatch.setenv("AGENTIC_SOLVER_ALLOW_LIVE_API", "1")
    monkeypatch.setenv(provider.upper() + "_API_KEY", "unit-test-only")
    selected = TOOLS[1]["name"]
    captured = []
    if provider == "anthropic":
        body = {"stop_reason": "tool_use", "content": [
            {"type": "thinking", "thinking": "Choose a different preconditioner."},
            {"type": "tool_use", "name": selected, "input": {}},
        ], "usage": {"input_tokens": 10, "output_tokens": 2}}
    else:
        body = {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": None, "tool_calls": [{"type": "function", "function": {
                "name": selected, "arguments": "{}",
            }}],
        }}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(body).encode()

    def urlopen(request, *, timeout):
        captured.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    client = client_for(provider)
    client.response_tool_call_adapter = lambda name, args: {"selected_branch": name, **args}
    result = client.create_chat_completion_with_tools(MESSAGES, response_tools=TOOLS)
    assert json.loads(result.content) == {"selected_branch": selected}
    assert result.trace.status == "success"
    assert result.trace.http_attempt_count == 1
    assert len(captured) == 1
    choice = captured[0]["tool_choice"]
    assert choice == ("required" if provider == "openai" else {
        "type": "any", "disable_parallel_tool_use": True,
    })

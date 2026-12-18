"""The Gemini client, and the property contribution C2 rests on.

C2 compares four channels that differ only in whether rendered panels are
attached. If attaching a panel also perturbed the text, the contrast would
measure prompt rewriting rather than the visual channel. These tests hold that
the text is byte-identical with and without pixels, that a channel cannot
inherit panels from the previous workload, and that the client refuses to reach
the network without both a key and an explicit opt-in.
"""

from __future__ import annotations

import base64

import pytest

from agentic_solver.config import live_provider_authorization
from agentic_solver.providers.gemini import (
    DEFAULT_ROOT_URL,
    GeminiChatClient,
    ImagePart,
    _extract_usage,
)
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ChatMessage

MESSAGES = [
    ChatMessage(role="system", content="authority rules"),
    ChatMessage(role="user", content="numeric workload card"),
]


def _client() -> GeminiChatClient:
    return GeminiChatClient(
        model="gemini-3.8-flash",
        temperature=None,
        thinking_level="medium",
        max_output_tokens=4096,
        timeout_sec=90.0,
        retry_policy=ProviderRetryPolicy(),
    )


def _panels(n: int) -> list[ImagePart]:
    names = ["structure_natural", "structure_rcm", "magnitude_positive", "magnitude_negative"]
    return [
        ImagePart(panel_id=names[i], png_bytes=b"\x89PNG\r\n\x1a\n" + bytes([i]))
        for i in range(n)
    ]


# --------------------------------------------------------------------------
# The C2 invariant
# --------------------------------------------------------------------------


def test_attaching_panels_leaves_the_text_byte_identical() -> None:
    client = _client()

    order = [part.panel_id for part in _panels(4)]
    client.attach_images([], canonical_panel_order=order)
    without, system_without = client._contents(MESSAGES)
    client.attach_images(_panels(4), canonical_panel_order=order)
    with_pixels, system_with = client._contents(MESSAGES)

    assert system_without == system_with
    text_without = [p for turn in without for p in turn["parts"] if "text" in p]
    text_with = [p for turn in with_pixels for p in turn["parts"] if "text" in p]
    assert text_without == text_with


def test_c2_panels_follow_shared_semantic_slots_without_arm_specific_text() -> None:
    client = _client()
    all_panels = _panels(4)
    order = [part.panel_id for part in all_panels]
    client.attach_images(
        [all_panels[2], all_panels[3]],
        canonical_panel_order=order,
    )

    contents, _ = client._contents(MESSAGES)
    parts = contents[-1]["parts"]
    text_parts = [part["text"] for part in parts if "text" in part]
    image_parts = [part for part in parts if "inline_data" in part]

    assert len(text_parts) == 5  # numeric card plus four fixed panel-slot labels
    assert "structure_natural" in text_parts[1]
    assert "structure_rcm" in text_parts[2]
    assert "magnitude_positive" in text_parts[3]
    assert "magnitude_negative" in text_parts[4]
    assert len(image_parts) == 2


def test_canonical_panel_order_rejects_an_unregistered_panel() -> None:
    with pytest.raises(ValueError, match="absent from the canonical order"):
        _client().attach_images(
            [ImagePart("unexpected", b"\x89PNG\r\n\x1a\ncontent")],
            canonical_panel_order=["structure_natural"],
        )


@pytest.mark.parametrize("count", [0, 2, 4], ids=["channel_C", "channel_D_or_E", "channel_G"])
def test_each_channel_sends_exactly_its_panels(count: int) -> None:
    client = _client()
    client.attach_images(_panels(count))

    contents, _ = client._contents(MESSAGES)
    images = [p for turn in contents for p in turn["parts"] if "inline_data" in p]

    assert len(images) == count


def test_a_workload_cannot_inherit_the_previous_panels() -> None:
    """attach_images replaces, so channel C after channel G still sends nothing."""

    client = _client()
    client.attach_images(_panels(4))
    client.attach_images([])

    contents, _ = client._contents(MESSAGES)

    assert not [p for turn in contents for p in turn["parts"] if "inline_data" in p]


def test_panels_are_inline_base64_png() -> None:
    png = b"\x89PNG\r\n\x1a\ndata"
    part = ImagePart(panel_id="structure_natural", png_bytes=png).to_part()

    assert part["inline_data"]["mime_type"] == "image/png"
    assert base64.b64decode(part["inline_data"]["data"]) == png


def test_image_part_rejects_non_png_bytes() -> None:
    with pytest.raises(ValueError, match="must contain PNG"):
        ImagePart(panel_id="structure_natural", png_bytes=b"not-a-png")


def test_each_panel_is_digested_so_a_ledger_can_prove_what_was_sent() -> None:
    a, b = _panels(2)

    assert a.sha256 != b.sha256
    assert len(a.sha256) == 64


# --------------------------------------------------------------------------
# Refusals and wiring
# --------------------------------------------------------------------------


def test_no_network_call_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        _client().create_chat_completion(MESSAGES)


def test_no_network_call_without_an_explicit_live_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-used")
    monkeypatch.delenv("AGENTIC_SOLVER_ALLOW_LIVE_API", raising=False)

    with pytest.raises(RuntimeError, match="Live API calls are disabled"):
        _client().create_chat_completion(MESSAGES)


def test_authorization_reports_both_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    auth = live_provider_authorization("gemini")

    assert auth.authorized is False
    assert auth.api_key_present is False


def test_the_endpoint_names_the_pinned_model() -> None:
    client = _client()

    assert client.endpoint == f"{DEFAULT_ROOT_URL}/models/gemini-3.8-flash:generateContent"
    assert client.transport == "gemini_generate_content"


def test_gemini_38_omits_deprecated_sampling_parameters() -> None:
    payload = _client()._request_payload(MESSAGES, response_tools=[])
    generation = payload["generationConfig"]

    assert "temperature" not in generation
    assert "topP" not in generation
    assert "topK" not in generation
    assert generation["thinkingConfig"] == {"thinkingLevel": "medium"}


def test_gemini_tool_schema_omits_unsupported_additional_properties() -> None:
    tool = {
        "name": "submit_action",
        "description": "Submit one action.",
        "input_schema": {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "additionalProperties": False,
                }
            },
            "required": ["nested"],
            "additionalProperties": False,
        },
    }

    payload = _client()._request_payload(MESSAGES, response_tools=[tool])
    parameters = payload["tools"][0]["functionDeclarations"][0]["parameters"]

    assert "additionalProperties" not in parameters
    assert "additionalProperties" not in parameters["properties"]["nested"]
    assert parameters["required"] == ["nested"]
    assert tool["input_schema"]["additionalProperties"] is False


def test_gemini_38_refuses_a_temperature() -> None:
    with pytest.raises(ValueError, match="requires temperature"):
        GeminiChatClient(
            model="gemini-3.8-flash",
            temperature=0.7,
            thinking_level="medium",
            max_output_tokens=4096,
            timeout_sec=90.0,
            retry_policy=ProviderRetryPolicy(),
        )


def test_usage_and_cost_include_separately_reported_thinking_tokens() -> None:
    usage = _extract_usage(
        '{"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":20,'
        '"thoughtsTokenCount":30,"totalTokenCount":150}}'
    )
    client = _client()
    client.input_price_per_million_usd = 0.75
    client.output_price_per_million_usd = 3.75

    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "reasoning_tokens": 30,
        "total_tokens": 150,
        "image_input_tokens": None,
    }
    assert client._provider_cost(usage) == pytest.approx(
        (100 * 0.75 + 50 * 3.75) / 1_000_000.0
    )

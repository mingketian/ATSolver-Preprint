from __future__ import annotations

from typing import Literal

from pydantic import Field

from agentic_solver.schemas import StrictModel


class ChatMessage(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderCallTrace(StrictModel):
    provider: str
    model: str
    endpoint: str
    transport: str | None = None
    status: Literal[
        "success",
        "skipped_missing_api_key",
        "skipped_live_api_disabled",
        "http_error",
        "provider_error",
        "parse_error",
    ]
    http_status: int | None = None
    latency_sec: float | None = None
    prompt_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    image_input_tokens: int | None = Field(default=None, ge=0)
    finish_reason: str | None = None
    provider_cost_usd: float | None = Field(default=None, ge=0.0)
    pricing_source: str | None = None
    response_text_sha256: str | None = None
    response_preview: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    # Transport attempts backing this one logical proposal. A retried call still
    # consumes exactly one proposal slot, so these fields are the only place the
    # ledger can distinguish "the model answered badly" from "the endpoint never
    # answered".
    http_attempt_count: int = Field(default=1, ge=1)
    attempt_http_statuses: str | None = None
    retry_sleep_sec: float = Field(default=0.0, ge=0.0)
    image_panel_ids: str | None = None
    image_panel_sha256s: str | None = None
    image_panel_count: int = Field(default=0, ge=0)
    render_time_sec: float = Field(default=0.0, ge=0.0)


class ProviderChatCompletion(StrictModel):
    content: str
    trace: ProviderCallTrace

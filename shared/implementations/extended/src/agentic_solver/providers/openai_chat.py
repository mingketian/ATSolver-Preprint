"""Fail-closed OpenAI Chat Completions client with typed tools and PNG inputs.

Transport is raw HTTP by design -- see ``providers/_http_common.py`` for why a
vendor SDK is not used here (the frozen ``ProviderRetryPolicy`` must be the
only retry loop in the process).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Literal

from agentic_solver.config import live_provider_authorization, openai_api_key
from agentic_solver.providers._http_common import (
    TypedProviderError,
    audit_provider_trace,
    billed_provider_cost,
    hard_timeout,
    nonnegative_int,
    preview_text,
    run_with_retry_policy,
    sha256_text,
    strict_json_loads,
)
from agentic_solver.providers.gemini import (
    _CANONICAL_PANEL_LABELS,
    IMAGE_MEDIA_TYPE,
    ImagePart,
)
from agentic_solver.providers.retry import ProviderRetryPolicy, parse_retry_after
from agentic_solver.providers.schemas import (
    ChatMessage,
    ProviderCallTrace,
    ProviderChatCompletion,
)
from agentic_solver.tracing.redaction import redact_value

DEFAULT_ROOT_URL = "https://api.openai.com/v1"

# Reasoning-family models whose frozen decoding setting is ``reasoning_effort``
# rather than temperature. Sampling knobs are omitted for these, so the plan
# must freeze an effort level instead.
EFFORT_ONLY_MODEL_PREFIXES = ("gpt-5.6", "gpt-6", "o1", "o3", "o4")
EFFORT_LEVELS = ("minimal", "low", "medium", "high")


def _is_effort_only(model: str) -> bool:
    return any(model.startswith(prefix) for prefix in EFFORT_ONLY_MODEL_PREFIXES)


class OpenAIProviderError(TypedProviderError):
    """Sanitized OpenAI failure carrying the formal trace."""


@dataclass
class OpenAIChatClient:
    """One logical typed proposal per call with transport-only retries."""

    model: str
    temperature: float | None
    max_output_tokens: int
    timeout_sec: float
    retry_policy: ProviderRetryPolicy
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None
    root_url: str = DEFAULT_ROOT_URL
    transport: Literal["openai_chat"] = "openai_chat"
    input_price_per_million_usd: float | None = None
    output_price_per_million_usd: float | None = None
    cache_read_price_per_million_usd: float | None = None
    cache_creation_price_per_million_usd: float | None = None
    pricing_source: str | None = None
    api_key: str | None = field(default=None, repr=False)
    response_tool_call_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None
    _image_parts: list[ImagePart] = field(default_factory=list, init=False, repr=False)
    _image_panel_order: tuple[str, ...] | None = field(
        default=None, init=False, repr=False
    )
    _render_time_sec: float = field(default=0.0, init=False, repr=False)

    provider: ClassVar[str] = "openai"
    name: ClassVar[str] = "openai"
    supports_vision: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError("OpenAI temperature must satisfy 0 <= temperature <= 2")
        if _is_effort_only(self.model):
            if self.temperature is not None:
                raise ValueError(
                    f"{self.model} is a reasoning model; omit temperature and freeze reasoning_effort"
                )
            if self.reasoning_effort is None:
                raise ValueError(f"{self.model} requires a frozen reasoning_effort")
        if self.reasoning_effort is not None and self.reasoning_effort not in EFFORT_LEVELS:
            raise ValueError(f"OpenAI reasoning_effort must be one of {EFFORT_LEVELS}")
        if self.max_output_tokens < 1:
            raise ValueError("OpenAI max_output_tokens must be positive")
        if self.timeout_sec <= 0.0:
            raise ValueError("OpenAI timeout_sec must be positive")

    @property
    def endpoint(self) -> str:
        return f"{self.root_url.rstrip('/')}/chat/completions"

    def attach_images(
        self,
        parts: list[ImagePart],
        *,
        render_time_sec: float = 0.0,
        canonical_panel_order: list[str] | None = None,
    ) -> None:
        """Replace panels and, for C2, bind them to shared labeled slots."""

        if render_time_sec < 0.0:
            raise ValueError("render_time_sec cannot be negative")
        panel_ids = [part.panel_id for part in parts]
        if len(set(panel_ids)) != len(panel_ids):
            raise ValueError("OpenAI image panel IDs must be unique per request")
        order = None if canonical_panel_order is None else tuple(canonical_panel_order)
        if order is not None:
            if not order or len(set(order)) != len(order):
                raise ValueError(
                    "canonical OpenAI panel order must be nonempty and unique"
                )
            unknown = sorted(set(panel_ids) - set(order))
            if unknown:
                raise ValueError(
                    f"OpenAI image panels are absent from the canonical order: {unknown}"
                )
        self._image_parts = list(parts)
        self._image_panel_order = order
        self._render_time_sec = float(render_time_sec)

    def create_chat_completion(
        self, messages: list[ChatMessage]
    ) -> ProviderChatCompletion:
        return self._create_chat_completion(messages, response_tools=[])

    def create_chat_completion_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        tools = [dict(tool) for tool in response_tools]
        names = [str(tool.get("name") or "") for tool in tools]
        if not tools or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("response tools must be nonempty with unique names")
        return self._create_chat_completion(messages, response_tools=tools)

    def _create_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        return run_with_retry_policy(
            lambda: self._attempt_chat_completion(
                messages, response_tools=response_tools
            ),
            policy=self.retry_policy,
            error_type=OpenAIProviderError,
        )

    def _messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        """Project shared text messages without changing bytes across C2 arms."""

        projected: list[dict[str, Any]] = []
        last_user_index = max(
            (
                index
                for index, message in enumerate(messages)
                if message.role == "user"
            ),
            default=-1,
        )
        if last_user_index < 0 and (self._image_parts or self._image_panel_order):
            raise ValueError("OpenAI image input requires a user message; refusing to drop panels")
        for index, message in enumerate(messages):
            if index != last_user_index or not (
                self._image_parts or self._image_panel_order
            ):
                projected.append({"role": message.role, "content": message.content})
                continue
            parts: list[dict[str, Any]] = [
                {"type": "text", "text": message.content}
            ]
            if self._image_panel_order is None:
                parts.extend(_image_part(part) for part in self._image_parts)
            else:
                by_id = {part.panel_id: part for part in self._image_parts}
                # Every C2 arm receives these exact same text parts in this
                # exact order. The intervention is solely whether a PNG is
                # inserted after its already-present semantic slot label.
                for panel_id in self._image_panel_order:
                    label = _CANONICAL_PANEL_LABELS.get(panel_id, panel_id)
                    parts.append(
                        {
                            "type": "text",
                            "text": (
                                "\n\nCanonical optional image panel slot "
                                f"{panel_id}: {label}."
                            ),
                        }
                    )
                    panel = by_id.get(panel_id)
                    if panel is not None:
                        parts.append(_image_part(panel))
            projected.append({"role": message.role, "content": parts})
        return projected

    def _attempt_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        authorization = live_provider_authorization("openai")
        if not authorization.authorized:
            trace = self._trace(
                status=authorization.skip_status or "provider_error",
                error_type=authorization.skip_error_type,
                error_message=authorization.skip_message,
            )
            audit_provider_trace(trace)
            raise OpenAIProviderError(trace)

        payload = self._request_payload(messages, response_tools=response_tools)
        started = time.monotonic()
        key = self.api_key or openai_api_key()
        if key is None:
            raise AssertionError("authorized OpenAI request has no API key")
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {key}",
            },
        )
        try:
            with hard_timeout(self.timeout_sec, label="OpenAI"):
                with urllib.request.urlopen(
                    request, timeout=self.timeout_sec
                ) as response:
                    http_status = response.status
                    response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            trace = self._trace(
                status="http_error",
                http_status=exc.code,
                latency_sec=time.monotonic() - started,
                response_text_sha256=sha256_text(body),
                response_preview=preview_text(body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
            )
            audit_provider_trace(trace)
            raise OpenAIProviderError(
                trace,
                retry_after_sec=parse_retry_after(
                    exc.headers.get("retry-after") if exc.headers is not None else None
                ),
            ) from exc
        except Exception as exc:
            trace = self._trace(
                status="provider_error",
                latency_sec=time.monotonic() - started,
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
            )
            audit_provider_trace(trace)
            raise OpenAIProviderError(trace) from exc

        usage = _extract_usage(response_body)
        cost = self._provider_cost(usage)
        try:
            raw = strict_json_loads(response_body, label="OpenAI")
            content = _extract_content(
                raw,
                expected_tool_names={str(tool["name"]) for tool in response_tools},
                tool_call_adapter=self.response_tool_call_adapter,
            )
        except Exception as exc:
            trace = self._trace(
                status="parse_error",
                http_status=http_status,
                latency_sec=time.monotonic() - started,
                usage=usage,
                provider_cost_usd=cost,
                response_text_sha256=sha256_text(response_body),
                response_preview=preview_text(response_body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
            )
            audit_provider_trace(trace)
            raise OpenAIProviderError(trace) from exc

        trace = self._trace(
            status="success",
            http_status=http_status,
            latency_sec=time.monotonic() - started,
            usage=usage,
            provider_cost_usd=cost,
            finish_reason=_finish_reason(raw),
            response_text_sha256=sha256_text(response_body),
            response_preview=preview_text(content),
        )
        audit_provider_trace(trace)
        return ProviderChatCompletion(content=content, trace=trace)

    def _request_payload(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages),
            "max_completion_tokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if response_tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        # No `strict: true`: see anthropic_chat.py -- the
                        # canonical action schema is not strict-compatible and
                        # trusted code revalidates the payload regardless.
                        "parameters": tool["input_schema"],
                    },
                }
                for tool in response_tools
            ]
            # Each native tool represents a different solver/preconditioner.
            # Require one call without forcing the first legal branch.
            payload["tool_choice"] = (
                {"type": "function", "function": {"name": response_tools[0]["name"]}}
                if len(response_tools) == 1 else "required"
            )
            payload["parallel_tool_calls"] = False
        return payload

    def _provider_cost(self, usage: dict[str, Any]) -> float | None:
        return billed_provider_cost(
            usage,
            input_price_per_million_usd=self.input_price_per_million_usd,
            output_price_per_million_usd=self.output_price_per_million_usd,
            cache_read_price_per_million_usd=self.cache_read_price_per_million_usd,
            cache_creation_price_per_million_usd=self.cache_creation_price_per_million_usd,
        )

    def _trace(
        self,
        *,
        status: str,
        http_status: int | None = None,
        latency_sec: float | None = None,
        usage: dict[str, Any] | None = None,
        provider_cost_usd: float | None = None,
        finish_reason: str | None = None,
        response_text_sha256: str | None = None,
        response_preview: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> ProviderCallTrace:
        return ProviderCallTrace(
            provider=self.provider,
            model=self.model,
            endpoint=self.endpoint,
            transport=self.transport,
            status=status,  # type: ignore[arg-type]
            http_status=http_status,
            latency_sec=latency_sec,
            **(usage or {}),
            finish_reason=finish_reason,
            provider_cost_usd=provider_cost_usd,
            pricing_source=self.pricing_source if provider_cost_usd is not None else None,
            response_text_sha256=response_text_sha256,
            response_preview=response_preview,
            error_type=error_type,
            error_message=error_message,
            **self._image_trace_fields(),
        )

    def _image_trace_fields(self) -> dict[str, Any]:
        return {
            "image_panel_ids": ",".join(part.panel_id for part in self._image_parts)
            or None,
            "image_panel_sha256s": ",".join(part.sha256 for part in self._image_parts)
            or None,
            "image_panel_count": len(self._image_parts),
            # Channel C still receives the statistics produced by this pass,
            # so preparation is charged even when no pixels are attached.
            "render_time_sec": self._render_time_sec,
        }


def _image_part(part: ImagePart) -> dict[str, Any]:
    encoded = base64.b64encode(part.png_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{IMAGE_MEDIA_TYPE};base64,{encoded}"},
    }


def _extract_content(
    raw: dict[str, Any],
    *,
    expected_tool_names: set[str],
    tool_call_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None,
) -> str:
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI response has no choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("OpenAI choice has no message")
    if expected_tool_names:
        calls = message.get("tool_calls")
        prose = str(message.get("content") or "").strip()
        if not isinstance(calls, list) or len(calls) != 1 or prose:
            raise ValueError("OpenAI must return exactly one tool call and no prose")
        function = calls[0].get("function") if isinstance(calls[0], dict) else None
        if not isinstance(function, dict):
            raise ValueError("OpenAI tool call is malformed")
        name = function.get("name")
        if name not in expected_tool_names:
            raise ValueError("OpenAI returned an undeclared tool call")
        # Arguments arrive as a JSON string, not an object.
        arguments = strict_json_loads(
            str(function.get("arguments") or ""), label="OpenAI tool arguments"
        )
        projected = (
            tool_call_adapter(str(name), arguments)
            if tool_call_adapter is not None
            else arguments
        )
        return json.dumps(projected, sort_keys=True, separators=(",", ":"))
    text = str(message.get("content") or "")
    if not text:
        raise ValueError("OpenAI response has no text")
    return text


def _finish_reason(raw: dict[str, Any]) -> str | None:
    choices = raw.get("choices") or []
    value = choices[0].get("finish_reason") if choices else None
    return str(value) if value is not None else None


def _extract_usage(response_body: str) -> dict[str, int | None]:
    empty = {
        "prompt_tokens": None,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }
    try:
        raw = strict_json_loads(response_body, label="OpenAI")
    except ValueError:
        return empty
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        return empty
    prompt_tokens = nonnegative_int(usage.get("prompt_tokens"))
    prompt_details = usage.get("prompt_tokens_details")
    cached = (
        nonnegative_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, dict)
        else None
    )
    # OpenAI reports cached_tokens as a SUBSET of prompt_tokens, while the
    # shared cost helper expects the standard-rate input to exclude cache
    # reads. Normalize to that convention here so the two providers price
    # identically.
    if prompt_tokens is not None and cached is not None:
        prompt_tokens = max(0, prompt_tokens - cached)
    completion_details = usage.get("completion_tokens_details")
    reasoning = (
        nonnegative_int(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, dict)
        else None
    )
    completion_tokens = nonnegative_int(usage.get("completion_tokens"))
    # Reasoning tokens are already inside completion_tokens; subtract them so
    # the shared helper's explicit reasoning term does not double-charge.
    if completion_tokens is not None and reasoning is not None:
        completion_tokens = max(0, completion_tokens - reasoning)
    return {
        "prompt_tokens": prompt_tokens,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": None,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning,
        "total_tokens": nonnegative_int(usage.get("total_tokens")),
    }


__all__ = [
    "DEFAULT_ROOT_URL",
    "EFFORT_LEVELS",
    "EFFORT_ONLY_MODEL_PREFIXES",
    "OpenAIChatClient",
    "OpenAIProviderError",
]

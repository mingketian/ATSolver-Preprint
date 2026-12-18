"""Fail-closed Anthropic Messages client with typed tools and PNG inputs.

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

from agentic_solver.config import anthropic_api_key, live_provider_authorization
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

DEFAULT_ROOT_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"

# Models that reject the legacy sampling knobs and take ``output_config.effort``
# as their frozen decoding setting instead. Passing ``temperature`` to one of
# these returns HTTP 400, so the plan must omit it.
EFFORT_ONLY_MODELS = frozenset(
    {
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-fable-5",
        "claude-fable-5-1",
    }
)
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


class AnthropicProviderError(TypedProviderError):
    """Sanitized Anthropic failure carrying the formal trace."""


@dataclass
class AnthropicChatClient:
    """One logical typed proposal per call with transport-only retries."""

    model: str
    temperature: float | None
    max_output_tokens: int
    timeout_sec: float
    retry_policy: ProviderRetryPolicy
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    root_url: str = DEFAULT_ROOT_URL
    transport: Literal["anthropic_messages"] = "anthropic_messages"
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

    provider: ClassVar[str] = "anthropic"
    name: ClassVar[str] = "anthropic"
    supports_vision: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= 1.0:
            raise ValueError("Anthropic temperature must satisfy 0 <= temperature <= 1")
        if self.model in EFFORT_ONLY_MODELS:
            if self.temperature is not None:
                raise ValueError(
                    f"{self.model} rejects temperature/top-p/top-k; omit them and freeze effort"
                )
            if self.effort is None:
                raise ValueError(f"{self.model} requires a frozen output_config.effort")
        if self.effort is not None and self.effort not in EFFORT_LEVELS:
            raise ValueError(f"Anthropic effort must be one of {EFFORT_LEVELS}")
        if self.max_output_tokens < 1:
            raise ValueError("Anthropic max_output_tokens must be positive")
        if self.timeout_sec <= 0.0:
            raise ValueError("Anthropic timeout_sec must be positive")

    @property
    def endpoint(self) -> str:
        return f"{self.root_url.rstrip('/')}/messages"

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
            raise ValueError("Anthropic image panel IDs must be unique per request")
        order = None if canonical_panel_order is None else tuple(canonical_panel_order)
        if order is not None:
            if not order or len(set(order)) != len(order):
                raise ValueError(
                    "canonical Anthropic panel order must be nonempty and unique"
                )
            unknown = sorted(set(panel_ids) - set(order))
            if unknown:
                raise ValueError(
                    f"Anthropic image panels are absent from the canonical order: {unknown}"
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
            error_type=AnthropicProviderError,
        )

    def _blocks(
        self, messages: list[ChatMessage]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Project shared text messages without changing bytes across C2 arms."""

        system_text = "\n\n".join(
            message.content for message in messages if message.role == "system"
        )
        turns: list[dict[str, Any]] = []
        non_system = [message for message in messages if message.role != "system"]
        for index, message in enumerate(non_system):
            blocks: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
            if index == len(non_system) - 1 and message.role == "user":
                if self._image_panel_order is None:
                    blocks.extend(_image_block(part) for part in self._image_parts)
                else:
                    by_id = {part.panel_id: part for part in self._image_parts}
                    # Every C2 arm receives these exact same text blocks in this
                    # exact order. The intervention is solely whether a PNG is
                    # inserted after its already-present semantic slot label.
                    for panel_id in self._image_panel_order:
                        label = _CANONICAL_PANEL_LABELS.get(panel_id, panel_id)
                        blocks.append(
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
                            blocks.append(_image_block(panel))
            turns.append(
                {
                    "role": "user" if message.role == "user" else "assistant",
                    "content": blocks,
                }
            )
        return turns, (system_text or None)

    def _attempt_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        authorization = live_provider_authorization("anthropic")
        if not authorization.authorized:
            trace = self._trace(
                status=authorization.skip_status or "provider_error",
                error_type=authorization.skip_error_type,
                error_message=authorization.skip_message,
            )
            audit_provider_trace(trace)
            raise AnthropicProviderError(trace)

        payload = self._request_payload(messages, response_tools=response_tools)
        started = time.monotonic()
        key = self.api_key or anthropic_api_key()
        if key is None:
            raise AssertionError("authorized Anthropic request has no API key")
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={
                "content-type": "application/json",
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
        )
        try:
            with hard_timeout(self.timeout_sec, label="Anthropic"):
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
            raise AnthropicProviderError(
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
            raise AnthropicProviderError(trace) from exc

        usage = _extract_usage(response_body)
        cost = self._provider_cost(usage)
        try:
            raw = strict_json_loads(response_body, label="Anthropic")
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
            raise AnthropicProviderError(trace) from exc

        trace = self._trace(
            status="success",
            http_status=http_status,
            latency_sec=time.monotonic() - started,
            usage=usage,
            provider_cost_usd=cost,
            finish_reason=str(raw.get("stop_reason") or "") or None,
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
        turns, system_text = self._blocks(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": turns,
        }
        if system_text is not None:
            payload["system"] = system_text
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.effort is not None:
            # Adaptive thinking plus a frozen effort level is the decoding
            # setting these models expose in place of temperature.
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": self.effort}
        if response_tools:
            payload["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    # No `strict: true`: the canonical action schema is a
                    # top-level `oneOf` whose branches carry optional
                    # parameters, which strict mode forbids. Trusted code
                    # validates the returned payload against that closed schema
                    # anyway, so strict would only convert a policy failure
                    # into an HTTP 400 infrastructure failure.
                    "input_schema": tool["input_schema"],
                }
                for tool in response_tools
            ]
            # Native tools bind different solver/preconditioner branches.
            # Fable/Mythos 5.1 reject forced tool use, including with adaptive
            # thinking. The response parser still requires exactly one call.
            # https://platform.claude.com/docs/en/build-with-claude/thinking
            if self.model in {"claude-fable-5-1", "claude-mythos-5-1"}:
                choice = {"type": "auto"}
            elif len(response_tools) == 1:
                choice = {"type": "tool", "name": response_tools[0]["name"]}
            else:
                choice = {"type": "any"}
            payload["tool_choice"] = {**choice, "disable_parallel_tool_use": True}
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


def _image_block(part: ImagePart) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": IMAGE_MEDIA_TYPE,
            "data": base64.b64encode(part.png_bytes).decode("ascii"),
        },
    }


def _extract_content(
    raw: dict[str, Any],
    *,
    expected_tool_names: set[str],
    tool_call_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None,
) -> str:
    stop_reason = str(raw.get("stop_reason") or "")
    if stop_reason == "refusal":
        raise ValueError("Anthropic declined the request")
    blocks = raw.get("content")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("Anthropic response has no content blocks")
    if expected_tool_names:
        calls = [item for item in blocks if _block_type(item) == "tool_use"]
        prose = "".join(
            str(item.get("text") or "")
            for item in blocks
            if _block_type(item) == "text"
        ).strip()
        if len(calls) != 1 or prose:
            raise ValueError("Anthropic must return exactly one tool call and no prose")
        call = calls[0]
        name = call.get("name")
        arguments = call.get("input")
        if name not in expected_tool_names or not isinstance(arguments, dict):
            raise ValueError("Anthropic returned an undeclared or malformed tool call")
        projected = (
            tool_call_adapter(str(name), arguments)
            if tool_call_adapter is not None
            else arguments
        )
        return json.dumps(projected, sort_keys=True, separators=(",", ":"))
    text = "".join(
        str(item.get("text") or "") for item in blocks if _block_type(item) == "text"
    )
    if not text:
        raise ValueError("Anthropic response has no text")
    return text


def _block_type(item: Any) -> str:
    return str(item.get("type") or "") if isinstance(item, dict) else ""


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
        raw = strict_json_loads(response_body, label="Anthropic")
    except ValueError:
        return empty
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        return empty
    prompt_tokens = nonnegative_int(usage.get("input_tokens"))
    cache_read = nonnegative_int(usage.get("cache_read_input_tokens"))
    cache_creation = nonnegative_int(usage.get("cache_creation_input_tokens"))
    completion_tokens = nonnegative_int(usage.get("output_tokens"))
    # Anthropic bills thinking inside output_tokens and does not report it
    # separately, so reasoning_tokens stays None rather than being guessed --
    # billed_provider_cost then charges output_tokens once, which is correct.
    total = sum(
        value
        for value in (prompt_tokens, cache_read, cache_creation, completion_tokens)
        if value is not None
    )
    return {
        "prompt_tokens": prompt_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": None,
        "total_tokens": total or None,
    }


__all__ = [
    "ANTHROPIC_VERSION",
    "DEFAULT_ROOT_URL",
    "EFFORT_LEVELS",
    "EFFORT_ONLY_MODELS",
    "AnthropicChatClient",
    "AnthropicProviderError",
]

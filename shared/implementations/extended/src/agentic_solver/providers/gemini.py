"""Fail-closed Gemini GenerateContent client with typed tools and PNG inputs."""

from __future__ import annotations

import base64
import hashlib
import json
import signal
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Literal

from agentic_solver.config import gemini_api_key, live_provider_authorization
from agentic_solver.providers.retry import (
    ProviderRetryPolicy,
    parse_retry_after,
    summarize_attempts,
)
from agentic_solver.providers.schemas import (
    ChatMessage,
    ProviderCallTrace,
    ProviderChatCompletion,
)
from agentic_solver.tracing.append_audit import append_private_audit
from agentic_solver.tracing.redaction import redact_value

DEFAULT_ROOT_URL = "https://generativelanguage.googleapis.com/v1beta"
IMAGE_MEDIA_TYPE = "image/png"
_CANONICAL_PANEL_LABELS = {
    "structure_natural": "natural-order log-binned nonzero-count structure",
    "structure_rcm": "RCM-order log-binned nonzero-count structure",
    "magnitude_positive": "natural-order positive-coefficient magnitude",
    "magnitude_negative": "natural-order absolute-negative-coefficient magnitude",
}
_UNSUPPORTED_GEMINI_SCHEMA_FIELDS = frozenset({"additionalProperties"})


def _gemini_function_schema(value: Any) -> Any:
    """Project JSON Schema to Gemini's supported function-declaration subset.

    Gemini rejects ``additionalProperties`` in FunctionDeclaration parameters.
    Trusted code still validates the returned tool payload against the canonical
    closed schema, so removing this provider-side hint does not widen the
    accepted action space.
    """

    if isinstance(value, dict):
        return {
            key: _gemini_function_schema(item)
            for key, item in value.items()
            if key not in _UNSUPPORTED_GEMINI_SCHEMA_FIELDS
        }
    if isinstance(value, list):
        return [_gemini_function_schema(item) for item in value]
    return value


@dataclass(frozen=True)
class ImagePart:
    """One hash-addressed rendered panel supplied to one Gemini request."""

    panel_id: str
    png_bytes: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.panel_id, str) or not self.panel_id.strip():
            raise ValueError("Gemini image panel_id cannot be empty")
        if not isinstance(self.png_bytes, bytes) or not self.png_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        ):
            raise ValueError("Gemini image parts must contain PNG bytes")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.png_bytes).hexdigest()

    def to_part(self) -> dict[str, Any]:
        return {
            "inline_data": {
                "mime_type": IMAGE_MEDIA_TYPE,
                "data": base64.b64encode(self.png_bytes).decode("ascii"),
            }
        }


class GeminiProviderError(RuntimeError):
    """Sanitized provider failure carrying the formal trace."""

    def __init__(
        self,
        trace: ProviderCallTrace,
        *,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(trace.error_message or trace.status)
        self.trace = trace
        self.retry_after_sec = retry_after_sec


@dataclass
class GeminiChatClient:
    """One logical typed proposal per call with transport-only retries."""

    model: str
    temperature: float | None
    max_output_tokens: int
    timeout_sec: float
    retry_policy: ProviderRetryPolicy
    thinking_level: Literal["low", "medium", "high"] | None = None
    root_url: str = DEFAULT_ROOT_URL
    transport: Literal["gemini_generate_content"] = "gemini_generate_content"
    input_price_per_million_usd: float | None = None
    output_price_per_million_usd: float | None = None
    pricing_source: str | None = None
    api_key: str | None = field(default=None, repr=False)
    response_tool_call_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None
    _image_parts: list[ImagePart] = field(default_factory=list, init=False, repr=False)
    _image_panel_order: tuple[str, ...] | None = field(
        default=None, init=False, repr=False
    )
    _render_time_sec: float = field(default=0.0, init=False, repr=False)

    provider: ClassVar[str] = "gemini"
    name: ClassVar[str] = "gemini"
    supports_vision: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Gemini temperature must satisfy 0 <= temperature <= 2")
        if self.model == "gemini-3.8-flash" and self.temperature is not None:
            raise ValueError(
                "gemini-3.8-flash requires temperature/top-p/top-k to be omitted"
            )
        if self.model == "gemini-3.8-flash" and self.thinking_level is None:
            raise ValueError("gemini-3.8-flash requires a frozen thinking_level")
        if self.max_output_tokens < 1:
            raise ValueError("Gemini max_output_tokens must be positive")
        if self.timeout_sec <= 0.0:
            raise ValueError("Gemini timeout_sec must be positive")

    @property
    def endpoint(self) -> str:
        return f"{self.root_url.rstrip('/')}/models/{self.model}:generateContent"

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
            raise ValueError("Gemini image panel IDs must be unique per request")
        order = (
            None
            if canonical_panel_order is None
            else tuple(canonical_panel_order)
        )
        if order is not None:
            if not order or len(set(order)) != len(order):
                raise ValueError("canonical Gemini panel order must be nonempty and unique")
            unknown = sorted(set(panel_ids) - set(order))
            if unknown:
                raise ValueError(
                    f"Gemini image panels are absent from the canonical order: {unknown}"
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

    def _contents(
        self, messages: list[ChatMessage]
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Project shared text messages without changing bytes across C2 arms."""

        system_text = "\n\n".join(
            message.content for message in messages if message.role == "system"
        )
        contents: list[dict[str, Any]] = []
        non_system = [message for message in messages if message.role != "system"]
        for index, message in enumerate(non_system):
            parts: list[dict[str, Any]] = [{"text": message.content}]
            if index == len(non_system) - 1 and message.role == "user":
                if self._image_panel_order is None:
                    parts.extend(part.to_part() for part in self._image_parts)
                else:
                    by_id = {part.panel_id: part for part in self._image_parts}
                    # Every C2 arm receives these exact same text parts in this
                    # exact order.  The intervention is solely whether a PNG is
                    # inserted after its already-present semantic slot label.
                    for panel_id in self._image_panel_order:
                        label = _CANONICAL_PANEL_LABELS.get(panel_id, panel_id)
                        parts.append(
                            {
                                "text": (
                                    "\n\nCanonical optional image panel slot "
                                    f"{panel_id}: {label}."
                                )
                            }
                        )
                        panel = by_id.get(panel_id)
                        if panel is not None:
                            parts.append(panel.to_part())
            contents.append(
                {
                    "role": "user" if message.role == "user" else "model",
                    "parts": parts,
                }
            )
        system_instruction = (
            {"parts": [{"text": system_text}]} if system_text else None
        )
        return contents, system_instruction

    def _create_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        policy = self.retry_policy
        attempt_statuses: list[int | None] = []
        slept_total = 0.0
        failed_latency_total = 0.0
        for attempt_index in range(1, policy.max_attempts + 1):
            try:
                completion = self._attempt_chat_completion(
                    messages,
                    response_tools=response_tools,
                )
            except GeminiProviderError as exc:
                attempt_statuses.append(exc.trace.http_status)
                failed_latency_total += float(exc.trace.latency_sec or 0.0)
                retryable = (
                    policy.is_retryable_status(exc.trace.http_status)
                    if exc.trace.status == "http_error"
                    else policy.retry_on_transport_error
                    and exc.trace.status == "provider_error"
                )
                delay = (
                    policy.backoff_sec(
                        attempt_index,
                        retry_after_sec=exc.retry_after_sec,
                        slept_total_sec=slept_total,
                    )
                    if retryable
                    else 0.0
                )
                if not retryable or attempt_index >= policy.max_attempts or delay <= 0.0:
                    exc.trace = exc.trace.model_copy(
                        update={
                            "http_attempt_count": attempt_index,
                            "attempt_http_statuses": summarize_attempts(attempt_statuses),
                            "retry_sleep_sec": slept_total,
                            "latency_sec": failed_latency_total + slept_total,
                        }
                    )
                    raise
                slept_total += delay
                time.sleep(delay)
                continue
            attempt_statuses.append(completion.trace.http_status)
            trace = completion.trace.model_copy(
                update={
                    "http_attempt_count": attempt_index,
                    "attempt_http_statuses": summarize_attempts(attempt_statuses),
                    "retry_sleep_sec": slept_total,
                    "latency_sec": failed_latency_total
                    + slept_total
                    + float(completion.trace.latency_sec or 0.0),
                }
            )
            return completion.model_copy(update={"trace": trace})
        raise AssertionError("retry loop must return or raise")

    def _attempt_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        authorization = live_provider_authorization("gemini")
        if not authorization.authorized:
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status=authorization.skip_status or "provider_error",
                error_type=authorization.skip_error_type,
                error_message=authorization.skip_message,
                **self._image_trace_fields(),
            )
            _audit_provider_trace(trace)
            raise GeminiProviderError(trace)

        payload = self._request_payload(messages, response_tools=response_tools)
        started = time.monotonic()
        key = self.api_key or gemini_api_key()
        if key is None:
            raise AssertionError("authorized Gemini request has no API key")
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        try:
            with _hard_timeout(self.timeout_sec):
                with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                    http_status = response.status
                    response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="http_error",
                http_status=exc.code,
                latency_sec=time.monotonic() - started,
                response_text_sha256=_sha256(body),
                response_preview=_preview(body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
                **self._image_trace_fields(),
            )
            _audit_provider_trace(trace)
            raise GeminiProviderError(
                trace,
                retry_after_sec=parse_retry_after(
                    exc.headers.get("Retry-After") if exc.headers is not None else None
                ),
            ) from exc
        except Exception as exc:
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="provider_error",
                latency_sec=time.monotonic() - started,
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
                **self._image_trace_fields(),
            )
            _audit_provider_trace(trace)
            raise GeminiProviderError(trace) from exc

        try:
            raw = _strict_json_loads(response_body)
            content = _extract_content(
                raw,
                expected_tool_names={str(tool["name"]) for tool in response_tools},
                tool_call_adapter=self.response_tool_call_adapter,
            )
        except Exception as exc:
            usage = _extract_usage(response_body)
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="parse_error",
                http_status=http_status,
                latency_sec=time.monotonic() - started,
                **usage,
                provider_cost_usd=self._provider_cost(usage),
                pricing_source=self.pricing_source
                if self._provider_cost(usage) is not None
                else None,
                response_text_sha256=_sha256(response_body),
                response_preview=_preview(response_body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
                **self._image_trace_fields(),
            )
            _audit_provider_trace(trace)
            raise GeminiProviderError(trace) from exc

        usage = _extract_usage(response_body)
        cost = self._provider_cost(usage)
        finish_reason = _finish_reason(raw)
        trace = ProviderCallTrace(
            provider=self.provider,
            model=self.model,
            endpoint=self.endpoint,
            transport=self.transport,
            status="success",
            http_status=http_status,
            latency_sec=time.monotonic() - started,
            **usage,
            finish_reason=finish_reason,
            provider_cost_usd=cost,
            pricing_source=self.pricing_source if cost is not None else None,
            response_text_sha256=_sha256(response_body),
            response_preview=_preview(content),
            **self._image_trace_fields(),
        )
        _audit_provider_trace(trace)
        return ProviderChatCompletion(content=content, trace=trace)

    def _request_payload(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        contents, system_instruction = self._contents(messages)
        generation_config: dict[str, Any] = {
            "maxOutputTokens": self.max_output_tokens,
        }
        if self.temperature is not None:
            generation_config["temperature"] = self.temperature
        if self.thinking_level is not None:
            generation_config["thinkingConfig"] = {
                "thinkingLevel": self.thinking_level,
            }
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        if response_tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["name"],
                            "description": tool.get("description", ""),
                            "parameters": _gemini_function_schema(
                                tool["input_schema"]
                            ),
                        }
                        for tool in response_tools
                    ]
                }
            ]
            payload["toolConfig"] = {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [tool["name"] for tool in response_tools],
                }
            }
        return payload

    def _provider_cost(self, usage: dict[str, Any]) -> float | None:
        if (
            self.input_price_per_million_usd is None
            or self.output_price_per_million_usd is None
            or usage.get("prompt_tokens") is None
            or usage.get("completion_tokens") is None
        ):
            return None
        # Gemini bills thinking tokens at the output-token rate.  The API
        # reports them separately from candidatesTokenCount, so omitting this
        # term would systematically understate the provider cost of a thinking
        # model even when usageMetadata is complete.
        reasoning_tokens = usage.get("reasoning_tokens")
        billed_output_tokens = float(usage["completion_tokens"]) + (
            float(reasoning_tokens) if reasoning_tokens is not None else 0.0
        )
        return (
            float(usage["prompt_tokens"]) * self.input_price_per_million_usd
            + billed_output_tokens * self.output_price_per_million_usd
        ) / 1_000_000.0

    def _image_trace_fields(self) -> dict[str, Any]:
        return {
            "image_panel_ids": ",".join(part.panel_id for part in self._image_parts)
            or None,
            "image_panel_sha256s": ",".join(
                part.sha256 for part in self._image_parts
            )
            or None,
            "image_panel_count": len(self._image_parts),
            # Channel C still receives the statistics produced by this pass,
            # so preparation is charged even when no pixels are attached.
            "render_time_sec": self._render_time_sec,
        }


def _extract_content(
    raw: dict[str, Any],
    *,
    expected_tool_names: set[str],
    tool_call_adapter: Callable[[str, dict[str, Any]], dict[str, Any]] | None,
) -> str:
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Gemini response has no candidate")
    parts = candidates[0].get("content", {}).get("parts", [])
    if not isinstance(parts, list):
        raise ValueError("Gemini candidate parts are malformed")
    if expected_tool_names:
        calls = [part.get("functionCall") for part in parts if "functionCall" in part]
        prose = "".join(str(part.get("text") or "") for part in parts).strip()
        if len(calls) != 1 or prose:
            raise ValueError("Gemini must return exactly one function call and no prose")
        call = calls[0]
        if not isinstance(call, dict):
            raise ValueError("Gemini function call is malformed")
        name = call.get("name")
        arguments = call.get("args")
        if name not in expected_tool_names or not isinstance(arguments, dict):
            raise ValueError("Gemini returned an undeclared or malformed function call")
        projected = (
            tool_call_adapter(str(name), arguments)
            if tool_call_adapter is not None
            else arguments
        )
        return json.dumps(projected, sort_keys=True, separators=(",", ":"))
    text = "".join(str(part.get("text") or "") for part in parts)
    if not text:
        raise ValueError("Gemini response has no text")
    return text


def _extract_usage(response_body: str) -> dict[str, int | None]:
    try:
        raw = _strict_json_loads(response_body)
    except ValueError:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
            "image_input_tokens": None,
        }
    usage = raw.get("usageMetadata") or {}
    return {
        "prompt_tokens": _nonnegative_int(usage.get("promptTokenCount")),
        "completion_tokens": _nonnegative_int(usage.get("candidatesTokenCount")),
        "reasoning_tokens": _nonnegative_int(usage.get("thoughtsTokenCount")),
        "total_tokens": _nonnegative_int(usage.get("totalTokenCount")),
        "image_input_tokens": sum(
            _nonnegative_int(detail.get("tokenCount")) or 0
            for detail in usage.get("promptTokensDetails") or []
            if str(detail.get("modality") or "").upper() == "IMAGE"
        )
        or None,
    }


def _finish_reason(raw: dict[str, Any]) -> str | None:
    candidates = raw.get("candidates") or []
    value = candidates[0].get("finishReason") if candidates else None
    return str(value) if value is not None else None


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _strict_json_loads(raw: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    value = json.loads(
        raw,
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda item: (_ for _ in ()).throw(
            ValueError(f"nonfinite JSON constant {item}")
        ),
    )
    if not isinstance(value, dict):
        raise ValueError("Gemini response root must be an object")
    return value


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _preview(text: str, limit: int = 600) -> str:
    return str(redact_value(text)).replace("\n", "\\n")[:limit]


def _audit_provider_trace(trace: ProviderCallTrace) -> None:
    append_private_audit(
        "AGENTIC_SOLVER_PROVIDER_AUDIT_LOG",
        {"event": "provider_call_completed", "trace": trace.model_dump(mode="json")},
    )


@contextmanager
def _hard_timeout(timeout_sec: float):
    if timeout_sec <= 0 or signal.getsignal(signal.SIGALRM) is None:
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)

    def raise_timeout(_signum, _frame):
        raise TimeoutError(f"Gemini provider call exceeded {timeout_sec:.1f}s")

    try:
        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


__all__ = [
    "DEFAULT_ROOT_URL",
    "GeminiChatClient",
    "GeminiProviderError",
    "ImagePart",
]

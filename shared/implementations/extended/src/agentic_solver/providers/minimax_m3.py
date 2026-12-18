"""Fail-closed MiniMax OpenAI-compatible chat client."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Callable, Literal, Protocol

from agentic_solver.config import live_provider_authorization, load_provider_settings
from agentic_solver.providers.retry import (
    ProviderRetryPolicy,
    parse_retry_after,
    summarize_attempts,
)
from agentic_solver.providers.schemas import ChatMessage, ProviderCallTrace, ProviderChatCompletion
from agentic_solver.tracing.redaction import redact_value
from agentic_solver.tracing.append_audit import append_private_audit


class ChatCompletionClient(Protocol):
    """Minimal provider interface consumed by the formal proposer."""

    def create_chat_completion(self, messages: list[ChatMessage]) -> ProviderChatCompletion:
        """Return one completion with auditable provider telemetry."""

        ...


class MiniMaxChatClient:
    """OpenAI-compatible MiniMax text client with fail-closed live-API gating."""

    provider = "minimax"

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        transport: Literal["openai_chat", "anthropic_messages"] = "openai_chat",
        timeout_sec: float | None = None,
        temperature: float = 0.01,
        max_completion_tokens: int = 1800,
        input_price_per_million_usd: float | None = None,
        output_price_per_million_usd: float | None = None,
        cache_read_price_per_million_usd: float | None = None,
        cache_creation_price_per_million_usd: float | None = None,
        pricing_source: str | None = None,
        response_tool: dict | None = None,
        response_tool_adapter: Callable[[dict], dict] | None = None,
        response_tools: list[dict] | None = None,
        response_tool_call_adapter: Callable[[str, dict], dict] | None = None,
        retry_policy: ProviderRetryPolicy | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        settings = load_provider_settings("minimax")
        self.api_key = api_key
        self.model = model or settings.model
        self.base_url = (base_url or settings.base_url or "https://api.minimax.io/v1").rstrip("/")
        self.transport = transport
        if self.transport == "anthropic_messages":
            root_url = self.base_url.removesuffix("/v1")
            self.endpoint = f"{root_url}/anthropic/v1/messages"
        else:
            self.endpoint = f"{self.base_url}/chat/completions"
        self.timeout_sec = float(timeout_sec if timeout_sec is not None else os.getenv("MINIMAX_TIMEOUT_SEC", "90"))
        self.temperature = float(temperature)
        if not 0.0 < self.temperature <= 1.0:
            raise ValueError("MiniMax temperature must satisfy 0 < temperature <= 1")
        self.max_completion_tokens = int(max_completion_tokens)
        self.input_price_per_million_usd = input_price_per_million_usd
        self.output_price_per_million_usd = output_price_per_million_usd
        self.cache_read_price_per_million_usd = cache_read_price_per_million_usd
        self.cache_creation_price_per_million_usd = cache_creation_price_per_million_usd
        self.pricing_source = pricing_source
        self.response_tool = dict(response_tool or {}) or None
        self.response_tool_adapter = response_tool_adapter
        self.response_tools = [dict(tool) for tool in (response_tools or [])] or None
        self.response_tool_call_adapter = response_tool_call_adapter
        if self.response_tool is not None and self.response_tools is not None:
            raise ValueError("configure either response_tool or response_tools, not both")
        self.retry_policy = retry_policy or ProviderRetryPolicy()
        self._sleep = sleep or time.sleep

    def configure_response_tool(self, response_tool: dict | None) -> None:
        """Narrow the typed tool to the current public workload action space."""
        self.response_tool = dict(response_tool or {}) or None
        self.response_tools = None

    def configure_response_tools(self, response_tools: list[dict]) -> None:
        """Expose branch-specific tools for one forced native decision."""
        tools = [dict(tool) for tool in response_tools]
        if not tools or len({tool.get("name") for tool in tools}) != len(tools):
            raise ValueError("response tools must be nonempty with unique names")
        self.response_tools = tools
        self.response_tool = None

    def create_chat_completion(self, messages: list[ChatMessage]) -> ProviderChatCompletion:
        """Call the configured MiniMax text model and return a redacted trace."""
        response_tools = self.response_tools or (
            [self.response_tool] if self.response_tool else []
        )
        return self._create_chat_completion(messages, response_tools=response_tools)

    def create_chat_completion_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict],
    ) -> ProviderChatCompletion:
        """Call MiniMax with request-scoped tools safe for concurrent workloads."""
        tools = [dict(tool) for tool in response_tools]
        if not tools or len({tool.get("name") for tool in tools}) != len(tools):
            raise ValueError("response tools must be nonempty with unique names")
        return self._create_chat_completion(messages, response_tools=tools)

    def _create_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict],
    ) -> ProviderChatCompletion:
        """Return one completion, retrying only transport-level refusals.

        Every path out of this method -- success or exhaustion -- corresponds to
        exactly one logical proposal. The retry loop never re-asks the model
        after it has produced content: a parse error or an unsupported action is
        the policy's answer and is charged as such.
        """

        policy = self.retry_policy
        attempt_statuses: list[int | None] = []
        slept_total = 0.0
        # Latency of the attempts that produced no content. It belongs to the
        # cost of obtaining this proposal, so it is folded into the consolidated
        # trace rather than discarded with the failed attempt.
        failed_latency_total = 0.0
        for attempt_index in range(1, policy.max_attempts + 1):
            try:
                completion = self._attempt_chat_completion(
                    messages, response_tools=response_tools
                )
            except MiniMaxProviderError as exc:
                attempt_statuses.append(exc.trace.http_status)
                failed_latency_total += float(exc.trace.latency_sec or 0.0)
                retryable = (
                    policy.is_retryable_status(exc.trace.http_status)
                    if exc.trace.status == "http_error"
                    else (
                        policy.retry_on_transport_error
                        and exc.trace.status == "provider_error"
                    )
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
                # A spent sleep budget ends the retry schedule. Continuing with
                # zero delay would hammer an endpoint that just asked us to wait
                # and would burn the workload deadline for nothing.
                if not retryable or attempt_index >= policy.max_attempts or delay <= 0.0:
                    # Each attempt already wrote its own raw transport audit
                    # record; only the consolidated trace travels onward as the
                    # single charged proposal.
                    exc.trace = exc.trace.model_copy(
                        update={
                            "http_attempt_count": attempt_index,
                            "attempt_http_statuses": summarize_attempts(attempt_statuses),
                            "retry_sleep_sec": slept_total,
                            **_consolidated_latency(
                                attempt_index,
                                attempt_latency_sec=None,
                                failed_latency_total=failed_latency_total,
                                slept_total=slept_total,
                            ),
                        }
                    )
                    raise
                slept_total += delay
                self._sleep(delay)
                continue
            attempt_statuses.append(completion.trace.http_status)
            trace = completion.trace.model_copy(
                update={
                    "http_attempt_count": attempt_index,
                    "attempt_http_statuses": summarize_attempts(attempt_statuses),
                    "retry_sleep_sec": slept_total,
                    **_consolidated_latency(
                        attempt_index,
                        attempt_latency_sec=completion.trace.latency_sec,
                        failed_latency_total=failed_latency_total,
                        slept_total=slept_total,
                    ),
                }
            )
            return completion.model_copy(update={"trace": trace})
        raise AssertionError("retry loop must return or raise")

    def _attempt_chat_completion(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict],
    ) -> ProviderChatCompletion:
        auth = live_provider_authorization("minimax")
        if not auth.live_api_enabled:
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="skipped_live_api_disabled",
                error_type=auth.skip_error_type or "LiveApiDisabled",
                error_message=auth.skip_message or "Live API calls are disabled",
            )
            _audit_provider_trace(trace)
            raise MiniMaxProviderError(trace)
        payload, headers = self._request_payload(
            messages,
            response_tools=response_tools,
        )
        started = time.monotonic()
        try:
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with _hard_timeout(self.timeout_sec):
                with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                    http_status = response.status
                    response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            response_body = exc.read().decode("utf-8", errors="replace")
            retry_after_sec = parse_retry_after(
                exc.headers.get("Retry-After") if exc.headers is not None else None
            )
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="http_error",
                http_status=exc.code,
                latency_sec=time.monotonic() - started,
                response_text_sha256=_sha256(response_body),
                response_preview=_preview(response_body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
            )
            _audit_provider_trace(trace)
            raise MiniMaxProviderError(trace, retry_after_sec=retry_after_sec) from exc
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
            )
            _audit_provider_trace(trace)
            raise MiniMaxProviderError(trace) from exc

        try:
            content = _extract_content(
                response_body,
                transport=self.transport,
                expected_tool_names={
                    str(tool["name"]) for tool in response_tools
                }
                or None,
                tool_input_adapter=self.response_tool_adapter,
                tool_call_adapter=self.response_tool_call_adapter,
            )
        except Exception as exc:
            usage = _extract_usage(response_body, transport=self.transport)
            metadata = _extract_completion_metadata(response_body, transport=self.transport)
            provider_cost = _provider_cost(
                usage,
                input_price_per_million_usd=self.input_price_per_million_usd,
                output_price_per_million_usd=self.output_price_per_million_usd,
                cache_read_price_per_million_usd=self.cache_read_price_per_million_usd,
                cache_creation_price_per_million_usd=self.cache_creation_price_per_million_usd,
            )
            trace = ProviderCallTrace(
                provider=self.provider,
                model=self.model,
                endpoint=self.endpoint,
                transport=self.transport,
                status="parse_error",
                http_status=http_status,
                latency_sec=time.monotonic() - started,
                prompt_tokens=usage.get("prompt_tokens"),
                cache_read_input_tokens=usage.get("cache_read_input_tokens"),
                cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=usage.get("reasoning_tokens"),
                total_tokens=usage.get("total_tokens"),
                finish_reason=metadata.get("finish_reason"),
                provider_cost_usd=provider_cost,
                pricing_source=self.pricing_source if provider_cost is not None else None,
                response_text_sha256=_sha256(response_body),
                response_preview=_preview(response_body),
                error_type=type(exc).__name__,
                error_message=str(redact_value(str(exc))),
            )
            _audit_provider_trace(trace)
            raise MiniMaxProviderError(trace) from exc

        usage = _extract_usage(response_body, transport=self.transport)
        metadata = _extract_completion_metadata(response_body, transport=self.transport)
        provider_cost = _provider_cost(
            usage,
            input_price_per_million_usd=self.input_price_per_million_usd,
            output_price_per_million_usd=self.output_price_per_million_usd,
            cache_read_price_per_million_usd=self.cache_read_price_per_million_usd,
            cache_creation_price_per_million_usd=self.cache_creation_price_per_million_usd,
        )
        trace = ProviderCallTrace(
            provider=self.provider,
            model=self.model,
            endpoint=self.endpoint,
            transport=self.transport,
            status="success",
            http_status=http_status,
            latency_sec=time.monotonic() - started,
            prompt_tokens=usage.get("prompt_tokens"),
            cache_read_input_tokens=usage.get("cache_read_input_tokens"),
            cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning_tokens=usage.get("reasoning_tokens"),
            total_tokens=usage.get("total_tokens"),
            finish_reason=metadata.get("finish_reason"),
            provider_cost_usd=provider_cost,
            pricing_source=self.pricing_source if provider_cost is not None else None,
            response_text_sha256=_sha256(response_body),
            response_preview=_preview(content),
        )
        _audit_provider_trace(trace)
        return ProviderChatCompletion(content=content, trace=trace)

    def _request_payload(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict] | None = None,
    ) -> tuple[dict, dict[str, str]]:
        if self.transport == "anthropic_messages":
            system = "\n".join(message.content for message in messages if message.role == "system")
            conversation = [
                {"role": message.role, "content": message.content}
                for message in messages
                if message.role != "system"
            ]
            payload = {
                "model": self.model,
                "messages": conversation,
                "temperature": self.temperature,
                "max_tokens": self.max_completion_tokens,
            }
            if system:
                payload["system"] = system
            if response_tools is None:
                response_tools = self.response_tools or (
                    [self.response_tool] if self.response_tool else []
                )
            if response_tools:
                payload["tools"] = response_tools
                if len(response_tools) > 1:
                    payload["tool_choice"] = {
                        "type": "any",
                        "disable_parallel_tool_use": True,
                    }
                else:
                    payload["tool_choice"] = {
                        "type": "tool",
                        "name": response_tools[0]["name"],
                    }
            return payload, {
                "X-Api-Key": self.api_key,
                "Anthropic-Version": "2023-06-01",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        return {
            "model": self.model,
            "reasoning_split": True,
            "messages": [message.model_dump(mode="json") for message in messages],
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
        }, {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }


def _consolidated_latency(
    attempt_index: int,
    *,
    attempt_latency_sec: float | None,
    failed_latency_total: float,
    slept_total: float,
) -> dict[str, float]:
    """Return the latency override for a retried call, or nothing for one attempt.

    A single-attempt call keeps whatever the attempt recorded, including the
    ``None`` that a request never sent leaves behind. Only a retried call needs
    its own total, because the discarded attempts and the backoff are real cost
    of obtaining that one proposal and would otherwise vanish from the ledger.
    """

    if attempt_index <= 1:
        return {}
    return {
        "latency_sec": float(attempt_latency_sec or 0.0)
        + failed_latency_total
        + slept_total
    }


class MiniMaxProviderError(RuntimeError):
    """Provider error wrapper that preserves redacted trace metadata."""

    def __init__(
        self,
        trace: ProviderCallTrace,
        *,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(trace.error_message or trace.status)
        self.retry_after_sec = retry_after_sec
        self.trace = trace


def _extract_content(
    response_body: str,
    *,
    transport: Literal["openai_chat", "anthropic_messages"] = "openai_chat",
    expected_tool_name: str | None = None,
    expected_tool_names: set[str] | None = None,
    tool_input_adapter: Callable[[dict], dict] | None = None,
    tool_call_adapter: Callable[[str, dict], dict] | None = None,
) -> str:
    parsed = json.loads(response_body)
    if transport == "anthropic_messages":
        blocks = parsed.get("content") if isinstance(parsed, dict) else None
        if not isinstance(blocks, list):
            raise ValueError("MiniMax Anthropic response missing content blocks")
        allowed_tool_names = set(expected_tool_names or ())
        if expected_tool_name:
            allowed_tool_names.add(expected_tool_name)
        if allowed_tool_names:
            observed_tool_blocks = [
                block
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "tool_use"
            ]
            tool_calls = [
                (str(block.get("name")), block.get("input"))
                for block in observed_tool_blocks
                if block.get("name") in allowed_tool_names
                and isinstance(block.get("input"), dict)
            ]
            if len(tool_calls) != 1:
                observed = [
                    {
                        "name": str(block.get("name")),
                        "input_type": type(block.get("input")).__name__,
                    }
                    for block in observed_tool_blocks
                ]
                raise ValueError(
                    "MiniMax Anthropic response missing exactly one expected tool call; "
                    f"observed={observed!r}"
                )
            tool_name, tool_input = tool_calls[0]
            if tool_call_adapter is not None:
                tool_input = tool_call_adapter(tool_name, tool_input)
            elif tool_input_adapter is not None:
                tool_input = tool_input_adapter(tool_input)
            return json.dumps(tool_input, sort_keys=True, separators=(",", ":"))
        text_blocks = [
            block.get("text")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        content = "".join(text_blocks)
        if not content:
            raise ValueError("MiniMax Anthropic response missing text content")
        return content
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("MiniMax response missing choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("MiniMax response missing message.content")
    return message["content"]


def _extract_usage(
    response_body: str,
    *,
    transport: Literal["openai_chat", "anthropic_messages"] = "openai_chat",
) -> dict[str, int | None]:
    try:
        parsed = json.loads(response_body)
    except Exception:
        return {
            "prompt_tokens": None,
            "uncached_input_tokens": None,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        }
    usage = parsed.get("usage") if isinstance(parsed, dict) else None
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": None,
            "uncached_input_tokens": None,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
        }
    if transport == "anthropic_messages":
        uncached_input_tokens = _usage_int(usage, "input_tokens")
        cache_read_input_tokens = _usage_int(usage, "cache_read_input_tokens") or 0
        cache_creation_input_tokens = _usage_int(usage, "cache_creation_input_tokens") or 0
        prompt_tokens = (
            (uncached_input_tokens or 0)
            + cache_read_input_tokens
            + cache_creation_input_tokens
        )
        completion_tokens = _usage_int(usage, "output_tokens")
    else:
        prompt_tokens = _usage_int(usage, "prompt_tokens", "input_tokens")
        details = usage.get("prompt_tokens_details")
        cache_read_input_tokens = (
            _usage_int(details, "cached_tokens") if isinstance(details, dict) else 0
        ) or 0
        cache_creation_input_tokens = 0
        uncached_input_tokens = (
            max(0, prompt_tokens - cache_read_input_tokens)
            if prompt_tokens is not None
            else None
        )
        completion_tokens = _usage_int(usage, "completion_tokens", "output_tokens")
    details = usage.get("completion_tokens_details")
    reasoning_tokens = _usage_int(details, "reasoning_tokens") if isinstance(details, dict) else None
    total_tokens = _usage_int(usage, "total_tokens")
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


def _extract_completion_metadata(
    response_body: str,
    *,
    transport: Literal["openai_chat", "anthropic_messages"] = "openai_chat",
) -> dict[str, str | None]:
    try:
        parsed = json.loads(response_body)
    except Exception:
        return {"finish_reason": None}
    if transport == "anthropic_messages":
        reason = parsed.get("stop_reason") if isinstance(parsed, dict) else None
    else:
        choices = parsed.get("choices") if isinstance(parsed, dict) else None
        first = choices[0] if isinstance(choices, list) and choices else None
        reason = first.get("finish_reason") if isinstance(first, dict) else None
    return {"finish_reason": reason if isinstance(reason, str) else None}


def _usage_int(usage: dict, *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
    return None


def _provider_cost(
    usage: dict[str, int | None],
    *,
    input_price_per_million_usd: float | None,
    output_price_per_million_usd: float | None,
    cache_read_price_per_million_usd: float | None,
    cache_creation_price_per_million_usd: float | None,
) -> float | None:
    if input_price_per_million_usd is None or output_price_per_million_usd is None:
        return None
    prompt_tokens = usage.get("prompt_tokens")
    uncached_input_tokens = usage.get("uncached_input_tokens")
    cache_read_tokens = usage.get("cache_read_input_tokens")
    cache_creation_tokens = usage.get("cache_creation_input_tokens")
    completion_tokens = usage.get("completion_tokens")
    if prompt_tokens is None or completion_tokens is None:
        return None
    if uncached_input_tokens is None:
        uncached_input_tokens = prompt_tokens
    if cache_read_tokens and cache_read_price_per_million_usd is None:
        return None
    if cache_creation_tokens and cache_creation_price_per_million_usd is None:
        return None
    return (
        float(uncached_input_tokens) * float(input_price_per_million_usd)
        + float(cache_read_tokens or 0) * float(cache_read_price_per_million_usd or 0.0)
        + float(cache_creation_tokens or 0)
        * float(cache_creation_price_per_million_usd or 0.0)
        + float(completion_tokens) * float(output_price_per_million_usd)
    ) / 1_000_000.0


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _audit_provider_trace(trace: ProviderCallTrace) -> None:
    append_private_audit(
        "AGENTIC_SOLVER_PROVIDER_AUDIT_LOG",
        {"event": "provider_call_completed", "trace": trace.model_dump(mode="json")},
    )


def _preview(text: str, limit: int = 600) -> str:
    sanitized = str(redact_value(text)).replace("\n", "\\n")
    return sanitized[:limit]


# Compatibility aliases keep old imports working while new protocols use the
# provider-generic names. They do not imply that V6 executes the retired M3 ID.
MiniMaxM3Client = MiniMaxChatClient
MiniMaxM3ProviderError = MiniMaxProviderError


__all__ = [
    "ChatCompletionClient",
    "MiniMaxChatClient",
    "MiniMaxProviderError",
    "MiniMaxM3Client",
    "MiniMaxM3ProviderError",
]


@contextmanager
def _hard_timeout(timeout_sec: float):
    """Bound urllib calls even when a proxy keeps the socket open without finishing."""
    if timeout_sec <= 0 or signal.getsignal(signal.SIGALRM) is None:
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)

    def _raise_timeout(_signum, _frame):
        raise TimeoutError(f"MiniMax provider call exceeded {timeout_sec:.1f}s hard timeout")

    try:
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)

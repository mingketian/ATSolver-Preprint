from __future__ import annotations

import hashlib
import json
import signal
import time
from contextlib import contextmanager
from typing import Any

from atsolver.providers.retry import (
    ProviderRetryPolicy,
    summarize_attempts,
)
from atsolver.providers.schemas import ProviderCallTrace, ProviderChatCompletion
from atsolver.tracing.append_audit import append_private_audit
from atsolver.tracing.redaction import redact_value


class TypedProviderError(RuntimeError):
    def __init__(
        self,
        trace: ProviderCallTrace,
        *,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(trace.error_message or trace.status)
        self.trace = trace
        self.retry_after_sec = retry_after_sec


def run_with_retry_policy(
    attempt,
    *,
    policy: ProviderRetryPolicy,
    error_type: type[TypedProviderError],
) -> ProviderChatCompletion:

    attempt_statuses: list[int | None] = []
    slept_total = 0.0
    failed_latency_total = 0.0
    for attempt_index in range(1, policy.max_attempts + 1):
        try:
            completion = attempt()
        except error_type as exc:
            attempt_statuses.append(exc.trace.http_status)
            failed_latency_total += float(exc.trace.latency_sec or 0.0)
            retryable = (
                policy.is_retryable_status(exc.trace.http_status)
                if exc.trace.status == "http_error"
                else policy.retry_on_transport_error and exc.trace.status == "provider_error"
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


def strict_json_loads(raw: str, *, label: str) -> dict[str, Any]:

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
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(f"nonfinite JSON constant {item}")),
    )
    if not isinstance(value, dict):
        raise ValueError(f"{label} response root must be an object")
    return value


def nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def preview_text(text: str, limit: int = 600) -> str:
    return str(redact_value(text)).replace("\n", "\\n")[:limit]


def audit_provider_trace(trace: ProviderCallTrace) -> None:
    append_private_audit(
        "AGENTIC_SOLVER_PROVIDER_AUDIT_LOG",
        {"event": "provider_call_completed", "trace": trace.model_dump(mode="json")},
    )


def billed_provider_cost(
    usage: dict[str, Any],
    *,
    input_price_per_million_usd: float | None,
    output_price_per_million_usd: float | None,
    cache_read_price_per_million_usd: float | None = None,
    cache_creation_price_per_million_usd: float | None = None,
) -> float | None:

    if (
        input_price_per_million_usd is None
        or output_price_per_million_usd is None
        or usage.get("prompt_tokens") is None
        or usage.get("completion_tokens") is None
    ):
        return None
    reasoning_tokens = usage.get("reasoning_tokens")
    billed_output = float(usage["completion_tokens"]) + (
        float(reasoning_tokens) if reasoning_tokens is not None else 0.0
    )
    cache_read = usage.get("cache_read_input_tokens")
    cache_creation = usage.get("cache_creation_input_tokens")
    standard_input = float(usage["prompt_tokens"])
    total = 0.0
    if cache_read_price_per_million_usd is not None and cache_read is not None:
        total += float(cache_read) * cache_read_price_per_million_usd
    elif cache_read is not None:
        standard_input += float(cache_read)
    if cache_creation_price_per_million_usd is not None and cache_creation is not None:
        total += float(cache_creation) * cache_creation_price_per_million_usd
    elif cache_creation is not None:
        standard_input += float(cache_creation)
    total += standard_input * input_price_per_million_usd
    total += billed_output * output_price_per_million_usd
    return total / 1_000_000.0


@contextmanager
def hard_timeout(timeout_sec: float, *, label: str):

    if timeout_sec <= 0 or signal.getsignal(signal.SIGALRM) is None:
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)

    def raise_timeout(_signum, _frame):
        raise TimeoutError(f"{label} provider call exceeded {timeout_sec:.1f}s")

    try:
        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)

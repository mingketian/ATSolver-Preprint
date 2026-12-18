"""Transport retries must absorb rate limits without spending proposal budget.

A 429/529 storm is not evidence about a policy. Before these tests the client
charged every refusal as a consumed proposal, so an arm's measured budget shrank
in proportion to how many requests it issued -- which penalised exactly the arms
that search hardest. These tests pin the two properties that make matched-budget
comparisons meaningful again: transport refusals are retried, and a retried call
is still one logical proposal.
"""

from __future__ import annotations

import email.message
import io
import urllib.error

import pytest

from agentic_solver.providers.minimax_m3 import MiniMaxChatClient, MiniMaxProviderError
from agentic_solver.providers.retry import (
    DEFAULT_RETRYABLE_HTTP_STATUSES,
    ProviderRetryPolicy,
    parse_retry_after,
)
from agentic_solver.providers.schemas import (
    ChatMessage,
    ProviderCallTrace,
    ProviderChatCompletion,
)


def _messages() -> list[ChatMessage]:
    return [ChatMessage(role="user", content="Return one typed action.")]


def _trace(status: str, *, http_status: int | None = None) -> ProviderCallTrace:
    return ProviderCallTrace(
        provider="minimax",
        model="MiniMax-M2.7",
        endpoint="https://example.invalid/v1/messages",
        transport="anthropic_messages",
        status=status,  # type: ignore[arg-type]
        http_status=http_status,
    )


def _client(**kwargs) -> MiniMaxChatClient:
    slept: list[float] = []
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        sleep=slept.append,
        **kwargs,
    )
    client.slept = slept  # type: ignore[attr-defined]
    return client


def _script(client: MiniMaxChatClient, outcomes: list[object]) -> list[int]:
    """Drive ``_attempt_chat_completion`` through a fixed outcome sequence."""

    calls: list[int] = []

    def fake_attempt(messages, *, response_tools):
        index = len(calls)
        calls.append(index)
        outcome = outcomes[index]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    client._attempt_chat_completion = fake_attempt  # type: ignore[assignment]
    return calls


# --------------------------------------------------------------------------
# Policy arithmetic
# --------------------------------------------------------------------------


def test_default_policy_treats_429_and_529_as_retryable() -> None:
    policy = ProviderRetryPolicy()

    assert policy.is_retryable_status(429) is True
    assert policy.is_retryable_status(529) is True
    assert policy.is_retryable_status(503) is True
    # Client-side contract errors are the provider's real answer, not a refusal.
    assert policy.is_retryable_status(400) is False
    assert policy.is_retryable_status(401) is False
    assert policy.is_retryable_status(404) is False
    assert policy.is_retryable_status(None) is False
    assert set(DEFAULT_RETRYABLE_HTTP_STATUSES) >= {429, 529}


def test_backoff_grows_exponentially_within_jitter_bounds() -> None:
    policy = ProviderRetryPolicy(
        initial_backoff_sec=1.0,
        backoff_multiplier=2.0,
        max_backoff_sec=60.0,
        max_total_retry_sleep_sec=600.0,
        jitter_ratio=0.25,
    )

    for attempt, base in ((1, 1.0), (2, 2.0), (3, 4.0), (4, 8.0)):
        delay = policy.backoff_sec(attempt)
        assert base * 0.75 <= delay <= base * 1.25


def test_backoff_is_clamped_by_max_backoff() -> None:
    policy = ProviderRetryPolicy(
        initial_backoff_sec=1.0,
        backoff_multiplier=10.0,
        max_backoff_sec=5.0,
        jitter_ratio=0.0,
    )

    assert policy.backoff_sec(1) == pytest.approx(1.0)
    assert policy.backoff_sec(2) == pytest.approx(5.0)
    assert policy.backoff_sec(9) == pytest.approx(5.0)


def test_retry_after_header_wins_but_stays_clamped() -> None:
    policy = ProviderRetryPolicy(
        max_retry_after_sec=30.0, max_total_retry_sleep_sec=60.0, jitter_ratio=0.0
    )

    assert policy.backoff_sec(1, retry_after_sec=7.5) == pytest.approx(7.5)
    # A hostile or mistaken header cannot stall the campaign indefinitely.
    assert policy.backoff_sec(1, retry_after_sec=9000.0) == pytest.approx(30.0)


def test_parse_retry_after_accepts_only_delta_seconds() -> None:
    assert parse_retry_after("12") == pytest.approx(12.0)
    assert parse_retry_after(" 3.5 ") == pytest.approx(3.5)
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("-1") is None
    # HTTP-date form is ignored rather than guessed across clock skew.
    assert parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None


def test_total_sleep_budget_caps_the_schedule() -> None:
    """Backoff may not outgrow the workload deadline it is charged against.

    The RQ1 primary panel uses end-to-end deadline scope, so provider idle time
    counts against the workload deadline. A retry schedule that ignored a total
    budget would convert a rate limit into a deadline failure.
    """

    policy = ProviderRetryPolicy(
        initial_backoff_sec=4.0,
        backoff_multiplier=2.0,
        max_backoff_sec=60.0,
        max_total_retry_sleep_sec=5.0,
        jitter_ratio=0.0,
    )

    assert policy.backoff_sec(1, slept_total_sec=0.0) == pytest.approx(4.0)
    # Only 1.0 s of the budget remains, so the next wait is truncated to it.
    assert policy.backoff_sec(2, slept_total_sec=4.0) == pytest.approx(1.0)
    assert policy.backoff_sec(3, slept_total_sec=5.0) == pytest.approx(0.0)
    assert policy.remaining_sleep_budget_sec(5.0) == pytest.approx(0.0)
    assert policy.remaining_sleep_budget_sec(9.0) == pytest.approx(0.0)


def test_default_policy_cannot_stall_the_tightest_contract_deadline() -> None:
    """Four proposals of default backoff must fit inside the 120 s floor."""

    policy = ProviderRetryPolicy()

    assert policy.max_total_retry_sleep_sec * 4 < 120.0


def test_exhausted_sleep_budget_stops_retrying_instead_of_hammering() -> None:
    client = _client(
        retry_policy=ProviderRetryPolicy(
            max_attempts=6,
            initial_backoff_sec=1.0,
            backoff_multiplier=1.0,
            max_total_retry_sleep_sec=2.0,
            jitter_ratio=0.0,
        )
    )
    calls = _script(
        client,
        [MiniMaxProviderError(_trace("http_error", http_status=429)) for _ in range(6)],
    )

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    # Two sleeps spend the 2 s budget; the third refusal ends the schedule even
    # though four attempts remained available.
    assert len(calls) == 3
    assert client.slept == [pytest.approx(1.0), pytest.approx(1.0)]  # type: ignore[attr-defined]
    assert excinfo.value.trace.retry_sleep_sec == pytest.approx(2.0)


def test_consolidated_latency_includes_failed_attempts_and_backoff() -> None:
    """Provider latency must not under-report the true cost of a retried call.

    Retries are the arm-dependent cost this fix introduces; hiding them would
    reintroduce the very asymmetry the retry policy exists to remove.
    """

    client = _client(
        retry_policy=ProviderRetryPolicy(
            max_attempts=3, initial_backoff_sec=0.5, jitter_ratio=0.0
        )
    )
    failed = _trace("http_error", http_status=429).model_copy(
        update={"latency_sec": 2.0}
    )
    success = ProviderChatCompletion(
        content="{}",
        trace=_trace("success", http_status=200).model_copy(
            update={"latency_sec": 3.0}
        ),
    )
    _script(client, [MiniMaxProviderError(failed), success])

    completion = client.create_chat_completion(_messages())

    # 2.0 failed + 0.5 backoff + 3.0 successful attempt.
    assert completion.trace.latency_sec == pytest.approx(5.5)
    assert completion.trace.retry_sleep_sec == pytest.approx(0.5)


def test_single_attempt_latency_is_left_exactly_as_recorded() -> None:
    """A call that never retried must be byte-identical to the old behaviour."""

    client = _client(retry_policy=ProviderRetryPolicy())
    unmeasured = _trace("skipped_live_api_disabled")
    assert unmeasured.latency_sec is None
    _script(client, [MiniMaxProviderError(unmeasured)])

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    # Not a measured zero: no request was sent, so the field stays unset.
    assert excinfo.value.trace.latency_sec is None
    assert excinfo.value.trace.http_attempt_count == 1
    assert excinfo.value.trace.retry_sleep_sec == pytest.approx(0.0)


def test_exhausted_call_reports_the_latency_it_consumed() -> None:
    client = _client(
        retry_policy=ProviderRetryPolicy(
            max_attempts=2, initial_backoff_sec=0.25, jitter_ratio=0.0
        )
    )
    failed = _trace("http_error", http_status=529).model_copy(
        update={"latency_sec": 1.5}
    )
    _script(client, [MiniMaxProviderError(failed), MiniMaxProviderError(failed)])

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    # 1.5 + 1.5 failed attempts plus 0.25 backoff between them.
    assert excinfo.value.trace.latency_sec == pytest.approx(3.25)


def test_policy_rejects_inconsistent_backoff_window() -> None:
    with pytest.raises(ValueError):
        ProviderRetryPolicy(initial_backoff_sec=10.0, max_backoff_sec=1.0)


def test_policy_rejects_duplicate_status_codes() -> None:
    with pytest.raises(ValueError):
        ProviderRetryPolicy(retryable_http_statuses=(429, 429))


# --------------------------------------------------------------------------
# Retry loop behaviour
# --------------------------------------------------------------------------


def test_rate_limited_call_retries_and_succeeds_as_one_proposal() -> None:
    client = _client(retry_policy=ProviderRetryPolicy(initial_backoff_sec=0.01))
    success = ProviderChatCompletion(
        content='{"action": "ok"}', trace=_trace("success", http_status=200)
    )
    calls = _script(
        client,
        [
            MiniMaxProviderError(_trace("http_error", http_status=429)),
            MiniMaxProviderError(_trace("http_error", http_status=529)),
            success,
        ],
    )

    completion = client.create_chat_completion(_messages())

    assert len(calls) == 3
    assert completion.content == '{"action": "ok"}'
    # One logical proposal, three transport attempts: the campaign ledger sees
    # a single charged call and can still audit what the endpoint did.
    assert completion.trace.http_attempt_count == 3
    assert completion.trace.attempt_http_statuses == "429,529,200"
    assert completion.trace.retry_sleep_sec > 0.0
    assert len(client.slept) == 2  # type: ignore[attr-defined]


def test_exhausted_retries_fail_closed_with_attempt_evidence() -> None:
    client = _client(
        retry_policy=ProviderRetryPolicy(max_attempts=3, initial_backoff_sec=0.01)
    )
    calls = _script(
        client,
        [MiniMaxProviderError(_trace("http_error", http_status=529)) for _ in range(3)],
    )

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    assert len(calls) == 3
    trace = excinfo.value.trace
    assert trace.status == "http_error"
    assert trace.http_attempt_count == 3
    assert trace.attempt_http_statuses == "529,529,529"
    assert len(client.slept) == 2  # type: ignore[attr-defined]


def test_non_retryable_status_fails_on_the_first_attempt() -> None:
    client = _client(retry_policy=ProviderRetryPolicy(initial_backoff_sec=0.01))
    calls = _script(
        client, [MiniMaxProviderError(_trace("http_error", http_status=400))]
    )

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    assert len(calls) == 1
    assert excinfo.value.trace.http_attempt_count == 1
    assert excinfo.value.trace.attempt_http_statuses == "400"
    assert client.slept == []  # type: ignore[attr-defined]


def test_parse_error_is_the_models_answer_and_is_never_retried() -> None:
    """A parsed-but-invalid response is a policy failure, not a transport one."""

    client = _client(retry_policy=ProviderRetryPolicy(initial_backoff_sec=0.01))
    calls = _script(
        client, [MiniMaxProviderError(_trace("parse_error", http_status=200))]
    )

    with pytest.raises(MiniMaxProviderError):
        client.create_chat_completion(_messages())

    assert len(calls) == 1
    assert client.slept == []  # type: ignore[attr-defined]


def test_live_api_refusal_is_not_retried() -> None:
    client = _client(retry_policy=ProviderRetryPolicy(initial_backoff_sec=0.01))
    calls = _script(client, [MiniMaxProviderError(_trace("skipped_live_api_disabled"))])

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    assert len(calls) == 1
    assert excinfo.value.trace.status == "skipped_live_api_disabled"


def test_transport_error_is_retried_when_the_policy_allows_it() -> None:
    client = _client(
        retry_policy=ProviderRetryPolicy(max_attempts=2, initial_backoff_sec=0.01)
    )
    success = ProviderChatCompletion(
        content="{}", trace=_trace("success", http_status=200)
    )
    calls = _script(
        client, [MiniMaxProviderError(_trace("provider_error")), success]
    )

    completion = client.create_chat_completion(_messages())

    assert len(calls) == 2
    assert completion.trace.http_attempt_count == 2
    assert completion.trace.attempt_http_statuses == "none,200"


def test_transport_retry_can_be_disabled_by_policy() -> None:
    client = _client(
        retry_policy=ProviderRetryPolicy(
            retry_on_transport_error=False, initial_backoff_sec=0.01
        )
    )
    calls = _script(client, [MiniMaxProviderError(_trace("provider_error"))])

    with pytest.raises(MiniMaxProviderError):
        client.create_chat_completion(_messages())

    assert len(calls) == 1


def test_single_attempt_policy_restores_the_previous_no_retry_behaviour() -> None:
    client = _client(retry_policy=ProviderRetryPolicy(max_attempts=1))
    calls = _script(
        client, [MiniMaxProviderError(_trace("http_error", http_status=429))]
    )

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    assert len(calls) == 1
    assert excinfo.value.trace.http_attempt_count == 1
    assert client.slept == []  # type: ignore[attr-defined]


# --------------------------------------------------------------------------
# Real HTTP path
# --------------------------------------------------------------------------


def _http_error(code: int, *, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        url="https://example.invalid/v1/messages",
        code=code,
        msg="rate limited",
        hdrs=headers,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"error": "rate limited"}'),
    )


def test_http_429_surfaces_retry_after_from_the_real_error_path(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_IO_API_KEY", "test-key-that-must-not-be-used")
    monkeypatch.setenv("AGENTIC_SOLVER_ALLOW_LIVE_API", "1")
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        retry_policy=ProviderRetryPolicy(max_attempts=1),
        response_tool={"name": "submit_action", "input_schema": {"type": "object"}},
    )

    def fake_urlopen(*_args, **_kwargs):
        raise _http_error(429, retry_after="4")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    with pytest.raises(MiniMaxProviderError) as excinfo:
        client.create_chat_completion(_messages())

    assert excinfo.value.trace.status == "http_error"
    assert excinfo.value.trace.http_status == 429
    assert excinfo.value.retry_after_sec == pytest.approx(4.0)


def test_http_429_then_recovery_consumes_one_logical_call(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_IO_API_KEY", "test-key-that-must-not-be-used")
    monkeypatch.setenv("AGENTIC_SOLVER_ALLOW_LIVE_API", "1")
    slept: list[float] = []
    client = MiniMaxChatClient(
        api_key="test-key-that-must-not-be-used",
        transport="anthropic_messages",
        retry_policy=ProviderRetryPolicy(max_attempts=3, jitter_ratio=0.0),
        sleep=slept.append,
        response_tool={"name": "submit_action", "input_schema": {"type": "object"}},
    )
    body = {
        "content": [
            {
                "type": "tool_use",
                "name": "submit_action",
                "input": {"solver": "gmres"},
            }
        ],
        "usage": {"input_tokens": 11, "output_tokens": 3},
    }
    attempts: list[int] = []

    class _Response:
        status = 200

        def read(self):
            import json as _json

            return _json.dumps(body).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def fake_urlopen(*_args, **_kwargs):
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise _http_error(429, retry_after="0.01")
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    completion = client.create_chat_completion(_messages())

    assert len(attempts) == 2
    assert completion.trace.http_attempt_count == 2
    assert completion.trace.attempt_http_statuses == "429,200"
    assert slept == [pytest.approx(0.01)]

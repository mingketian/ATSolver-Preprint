"""Prespecified provider retry policy shared by every applicable arm.

A transport-level refusal (rate limit, overload, connection reset) is an
infrastructure event, not a policy decision. Charging it as a consumed proposal
slot makes the observed budget depend on how many requests an arm happens to
issue, which biases matched-budget comparisons against the arms that call most.
This module defines the single frozen policy that turns bounded transport
retries into one logical proposal, so budget accounting stays arm-independent.

The policy is data, not behaviour: it is bound into the campaign plan and enters
the plan hash, so a run cannot silently widen its own retry allowance.
"""

from __future__ import annotations

import random
from typing import Iterable

from pydantic import Field, model_validator

from agentic_solver.schemas import StrictModel

# Transport-level refusals that carry no model output and are safe to repeat.
# 408 request timeout, 409 conflict, 425 too early, 429 rate limited,
# 500/502/503/504 server-side faults, 529 provider overload.
DEFAULT_RETRYABLE_HTTP_STATUSES: tuple[int, ...] = (
    408,
    409,
    425,
    429,
    500,
    502,
    503,
    504,
    529,
)


class ProviderRetryPolicy(StrictModel):
    """Frozen bounded-retry contract for one provider transport."""

    max_attempts: int = Field(default=4, ge=1, le=20)
    retryable_http_statuses: tuple[int, ...] = DEFAULT_RETRYABLE_HTTP_STATUSES
    retry_on_transport_error: bool = True
    initial_backoff_sec: float = Field(default=0.5, gt=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    max_backoff_sec: float = Field(default=8.0, gt=0.0)
    jitter_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    respect_retry_after: bool = True
    max_retry_after_sec: float = Field(default=10.0, gt=0.0)
    # Total backoff allowed for one logical proposal. Contracts whose deadline
    # scope is end-to-end orchestration charge provider and idle time against
    # the workload deadline, so an unbounded retry schedule would convert a rate
    # limit into a deadline failure -- trading one infrastructure artefact for
    # another. The default leaves the 120 s floor in the current contract grid
    # usable across a four-proposal horizon; plans with tighter deadlines must
    # lower it explicitly rather than inherit a stall.
    max_total_retry_sleep_sec: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def validate_backoff(self) -> "ProviderRetryPolicy":
        if self.max_backoff_sec < self.initial_backoff_sec:
            raise ValueError("max_backoff_sec must be at least initial_backoff_sec")
        if len(set(self.retryable_http_statuses)) != len(self.retryable_http_statuses):
            raise ValueError("retryable_http_statuses must be unique")
        if any(status < 100 or status > 599 for status in self.retryable_http_statuses):
            raise ValueError("retryable_http_statuses must be HTTP status codes")
        return self

    def is_retryable_status(self, http_status: int | None) -> bool:
        """Return whether one HTTP status is a repeatable transport refusal."""

        if http_status is None:
            return False
        return int(http_status) in set(self.retryable_http_statuses)

    def remaining_sleep_budget_sec(self, slept_total_sec: float) -> float:
        """Return how much backoff this logical proposal may still spend."""

        return max(0.0, self.max_total_retry_sleep_sec - float(slept_total_sec))

    def backoff_sec(
        self,
        attempt_index: int,
        *,
        retry_after_sec: float | None = None,
        slept_total_sec: float = 0.0,
    ) -> float:
        """Return the sleep before the attempt following ``attempt_index``.

        ``attempt_index`` is 1-based over transport attempts already made. A
        server-supplied ``Retry-After`` wins over the exponential schedule when
        the policy honours it, because the server knows its own window; it is
        still clamped so one hostile header cannot stall a campaign.
        """

        if attempt_index < 1:
            raise ValueError("attempt_index is 1-based over completed attempts")
        budget = self.remaining_sleep_budget_sec(slept_total_sec)
        if budget <= 0.0:
            return 0.0
        if (
            self.respect_retry_after
            and retry_after_sec is not None
            and retry_after_sec >= 0.0
        ):
            return float(min(retry_after_sec, self.max_retry_after_sec, budget))
        base = self.initial_backoff_sec * (self.backoff_multiplier ** (attempt_index - 1))
        base = min(base, self.max_backoff_sec)
        if self.jitter_ratio <= 0.0:
            return float(min(base, budget))
        # Full-width symmetric jitter decorrelates concurrent shards that would
        # otherwise re-collide on the same window boundary. It is deliberately
        # not seeded: correlated waits are the failure mode being avoided, and
        # the realized sleep changes no model input or numerical result.
        low = base * (1.0 - self.jitter_ratio)
        high = base * (1.0 + self.jitter_ratio)
        return float(min(random.uniform(low, high), self.max_backoff_sec, budget))


def parse_retry_after(value: str | None) -> float | None:
    """Return ``Retry-After`` seconds, or None when absent or not a delay.

    Only the delta-seconds form is honoured. The HTTP-date form is ignored
    rather than guessed, because clock skew between the runner and the provider
    would otherwise produce an unbounded or negative wait.
    """

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return None
    if seconds < 0.0:
        return None
    return seconds


def summarize_attempts(statuses: Iterable[int | None]) -> str:
    """Return a compact audit label for the transport attempts of one call."""

    return ",".join("none" if status is None else str(int(status)) for status in statuses)


__all__ = [
    "DEFAULT_RETRYABLE_HTTP_STATUSES",
    "ProviderRetryPolicy",
    "parse_retry_after",
    "summarize_attempts",
]

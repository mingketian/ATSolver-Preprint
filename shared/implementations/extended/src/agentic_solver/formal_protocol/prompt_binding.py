"""Shared runtime/preflight normalization for frozen prompt conditions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def resolve_live_prompt_condition(evaluation_panel: Mapping[str, Any]) -> str:
    """Return the concrete prompt condition used by a live proposer.

    Lifecycle panels distinguish provider-driven arms from deterministic controls
    in their frozen metadata.  Only the provider-driven arms reach the live
    proposer factory, so that scoped condition resolves to the ordinary expert
    guided prompt at runtime.
    """

    condition = str(
        evaluation_panel.get("expert_prior_condition")
        or evaluation_panel.get("teacher_baseline_prompt_condition")
        or "direct"
    )
    if condition == "expert_guided_for_provider_arms":
        return "expert_guided"
    if condition in {"direct", "expert_guided"}:
        return condition
    raise ValueError(
        "expert_prior_condition must be direct, expert_guided, or "
        "expert_guided_for_provider_arms"
    )

from __future__ import annotations

import re
from typing import Any

SECRET_KEY_PATTERN = re.compile(r"(api[_-]?key|token|password|secret|authorization)", re.IGNORECASE)
BEARER_PATTERN = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+")
TOKEN_USAGE_FIELDS = {
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "llm_prompt_tokens",
    "llm_completion_tokens",
    "llm_total_tokens",
}


def redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if (
                SECRET_KEY_PATTERN.search(key_text)
                and key_text.lower() not in TOKEN_USAGE_FIELDS
                and not key_text.lower().endswith("_present")
            ):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_value(item)
        return redacted
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return BEARER_PATTERN.sub("Bearer [REDACTED]", value)
    return value

"""Crash-tolerant private JSONL audit records for formal experiment workers."""

from __future__ import annotations

import json
import os
import time
from typing import Any


def append_private_audit(env_name: str, payload: dict[str, Any]) -> None:
    """Append and fsync one compact record when the runner declares an audit path."""
    path = os.getenv(env_name)
    if not path:
        return
    record = {
        "recorded_unix_sec": time.time(),
        "pid": os.getpid(),
        **payload,
    }
    encoded = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["append_private_audit"]

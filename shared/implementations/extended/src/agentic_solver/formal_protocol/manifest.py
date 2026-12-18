"""Canonical serialization and immutable manifest hashing."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel

from agentic_solver.formal_protocol.schemas import FormalActionProposal, FormalProtocolManifest


def canonical_json(value: BaseModel | dict[str, Any] | list[Any]) -> str:
    raw: Any = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    if isinstance(raw, dict) and "manifest_sha256" in raw:
        raw = {key: item for key, item in raw.items() if key != "manifest_sha256"}
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_sha256(value: BaseModel | dict[str, Any] | list[Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def formal_proposal_sha256(proposal: FormalActionProposal) -> str:
    """Hash only behavior-authoritative proposal fields."""
    payload = proposal.model_dump(mode="json")
    if payload.get("action") is not None:
        payload["action"]["tolerance_hint"] = None
    return canonical_sha256(payload)


def bind_manifest(manifest: FormalProtocolManifest) -> FormalProtocolManifest:
    """Return a copy carrying the hash of every protocol field except the hash itself."""
    return manifest.model_copy(update={"manifest_sha256": canonical_sha256(manifest)})


def verify_manifest(manifest: FormalProtocolManifest) -> bool:
    return bool(manifest.manifest_sha256) and manifest.manifest_sha256 == canonical_sha256(manifest)

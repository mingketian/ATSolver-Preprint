"""Canonical sealing and verification for teacher-approved protocol artifacts."""

from __future__ import annotations

from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256


def seal_artifact(payload: dict[str, Any]) -> dict[str, Any]:
    sealed = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    if sealed.get("status") not in {"frozen", "pass", "complete"}:
        raise ValueError("only approved frozen/pass/complete artifacts may be sealed")
    blockers = _unresolved_blockers(sealed)
    if blockers:
        raise ValueError("artifact contains unresolved blockers: " + ";".join(blockers))
    return {**sealed, "artifact_sha256": canonical_sha256(sealed)}


def verify_sealed_artifact(payload: dict[str, Any]) -> bool:
    expected = payload.get("artifact_sha256")
    unsealed = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    return isinstance(expected, str) and expected == canonical_sha256(unsealed)


def _unresolved_blockers(value: Any, *, path: str = "") -> list[str]:
    blockers: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            current = f"{path}.{key}" if path else key
            if key in {"freeze_blocker", "freeze_blockers"} and item:
                blockers.append(current)
            blockers.extend(_unresolved_blockers(item, path=current))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            blockers.extend(_unresolved_blockers(item, path=f"{path}[{index}]"))
    elif isinstance(value, str) and any(token in value.lower() for token in ("placeholder", "must-be-replaced", "todo", "tbd")):
        blockers.append(path or "value")
    return blockers

"""Fail-closed publication gate for formal campaign release."""

from __future__ import annotations

from agentic_solver.formal_protocol.manifest import verify_manifest
from agentic_solver.formal_protocol.schemas import FormalProtocolManifest, GateCheck


def evaluate_release_gate(manifest: FormalProtocolManifest, checks: list[GateCheck]) -> tuple[bool, list[str]]:
    """Release only a hash-bound manifest with every required factual gate passing."""
    failures: list[str] = []
    if not verify_manifest(manifest):
        failures.append("manifest_hash_invalid")
    check_by_id = {check.check_id: check for check in checks}
    for check_id in manifest.required_gate_ids:
        check = check_by_id.get(check_id)
        if check is None:
            failures.append(f"required_gate_missing:{check_id}")
        elif check.status != "pass":
            failures.append(f"required_gate_not_passed:{check_id}:{check.status}")
        elif not check.evidence_artifacts:
            failures.append(f"required_gate_evidence_missing:{check_id}")
    return not failures, failures

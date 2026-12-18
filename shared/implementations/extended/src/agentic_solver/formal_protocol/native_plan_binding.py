"""Construct and validate native driver bindings used by formal plans."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_execution import (
    validate_native_build_receipt_sources,
)


def build_native_driver_binding(hypre_path: Path, superlu_path: Path) -> dict:
    """Build one environment binding from the current native build receipts."""

    validate_native_build_receipt_sources(hypre_path)
    validate_native_build_receipt_sources(superlu_path)
    hypre = _load_receipt(hypre_path)
    superlu = _load_receipt(superlu_path)
    if hypre.get("schema_version") != "autopcg-hypre-native-build-receipt-v3":
        raise ValueError("unexpected HYPRE native build receipt schema")
    if (
        superlu.get("schema_version")
        != "autopcg-superlu-serial-session-build-receipt-v2"
    ):
        raise ValueError("unexpected serial SuperLU build receipt schema")
    if "superlu_mt" in json.dumps(superlu, sort_keys=True):
        raise ValueError("formal native binding must not contain SuperLU_MT")
    binding = {
        "schema_version": "atsolver-native-driver-binding-v1",
        "execution_platform": "autopcg_native_v1",
        "hypre": {
            "version": ".".join(str(value) for value in hypre["hypre_version"]),
            "commit": hypre["hypre_commit"],
            "executable_sha256": hypre["executable"]["sha256"],
            "receipt_sha256": _sha256_file(hypre_path),
        },
        "superlu_serial": {
            "version": superlu["superlu_serial_version"],
            "commit": superlu["superlu_serial_commit"],
            "executable_sha256": superlu["executable"]["sha256"],
            "receipt_sha256": _sha256_file(superlu_path),
        },
        "backend_versions": {
            "hypre_native_session": (
                f"{'.'.join(str(value) for value in hypre['hypre_version'])}"
                f"@{hypre['hypre_commit']}"
            ),
            "superlu_serial_session": (
                f"{superlu['superlu_serial_version']}"
                f"@{superlu['superlu_serial_commit']}"
            ),
        },
        "resource_contract": "linux_cgroup_v2_required_for_formal_efficacy",
    }
    binding["environment_fingerprint_sha256"] = canonical_sha256(binding)
    return binding


def native_driver_binding_from_plan(path: Path) -> dict:
    """Load only a complete, self-consistent native binding from a plan."""

    plan = load_campaign_plan(path, require_frozen=False)
    binding = dict(plan.evaluation_panel.get("native_driver_binding") or {})
    required = {
        "schema_version",
        "execution_platform",
        "hypre",
        "superlu_serial",
        "backend_versions",
        "resource_contract",
        "environment_fingerprint_sha256",
    }
    if set(binding) != required:
        raise ValueError("native binding source plan has an incomplete binding")
    if binding["schema_version"] != "atsolver-native-driver-binding-v1":
        raise ValueError("native binding source plan has an unexpected schema")
    if binding["execution_platform"] != "autopcg_native_v1":
        raise ValueError("native binding source plan has an unexpected platform")
    if (
        binding["resource_contract"]
        != "linux_cgroup_v2_required_for_formal_efficacy"
    ):
        raise ValueError("native binding source plan has an unexpected resource contract")
    identity = {
        key: value
        for key, value in binding.items()
        if key != "environment_fingerprint_sha256"
    }
    if binding["environment_fingerprint_sha256"] != canonical_sha256(identity):
        raise ValueError("native binding source plan fingerprint is inconsistent")
    return binding


def _load_receipt(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"build receipt must be an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


__all__ = ["build_native_driver_binding", "native_driver_binding_from_plan"]

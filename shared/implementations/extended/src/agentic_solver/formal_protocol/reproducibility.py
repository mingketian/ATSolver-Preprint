"""Artifact hashing, replay certificates, and public/private leakage audits."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.environment import numeric_environment_snapshot

PUBLIC_FORBIDDEN_PATTERNS = {
    "api_key_material": re.compile(r"(?:sk-|nvapi-)[A-Za-z0-9_\-]{12,}"),
    "api_key_name": re.compile(r"(?:MINIMAX|NVIDIA|OPENAI)_[A-Z_]*API_KEY"),
    "local_user_path": re.compile(r"/(?:Users|home)/[^/\s\"']+"),
    "traceback": re.compile(r"Traceback \(most recent call last\)"),
    "private_solution": re.compile(r"\bx_true\b", re.IGNORECASE),
    "private_identifier": re.compile(r"\b(?:case_id|workload_id|matrix_sha256|rhs_sha256)\b"),
}


def build_reproducibility_bundle(*, repo_root: Path, result_root: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    privacy = audit_public_artifacts(result_root)
    environment = environment_snapshot(repo_root)
    environment_path = output_dir / "environment.json"
    environment_path.write_text(json.dumps(environment, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    privacy_path = output_dir / "privacy_audit.json"
    privacy_path.write_text(json.dumps(privacy, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    replay_certificates = _replay_certificates(result_root, environment_sha256=canonical_sha256(environment))
    replay_path = output_dir / "replay_certificates.json"
    replay_path.write_text(json.dumps(replay_certificates, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    artifact_index = _artifact_index(result_root, excluded={output_dir / "artifact_index.json"})
    index_payload = {
        "status": "complete" if privacy["passed"] else "blocked",
        "result_root": ".",
        "environment_sha256": canonical_sha256(environment),
        "privacy_audit_sha256": canonical_sha256(privacy),
        "artifact_count": len(artifact_index),
        "artifacts": artifact_index,
        "replay_certificate_count": len(replay_certificates),
    }
    index_path = output_dir / "artifact_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index_payload


def audit_public_artifacts(result_root: Path) -> dict[str, Any]:
    violations = []
    public_files = sorted(path for path in result_root.glob("**/public/*") if path.is_file())
    for path in public_files:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PUBLIC_FORBIDDEN_PATTERNS.items():
            if pattern.search(text):
                violations.append({"artifact": str(path.relative_to(result_root)), "violation": label})
    return {
        "passed": not violations,
        "public_file_count": len(public_files),
        "violations": violations,
        "policy": sorted(PUBLIC_FORBIDDEN_PATTERNS),
    }


def environment_snapshot(repo_root: Path) -> dict[str, Any]:
    packages = {}
    for name in ("agentic-solver", "numpy", "scipy", "pyamg", "pydantic", "matplotlib", "langgraph", "psutil"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "packages": packages,
        "numerical_thread_environment": numeric_environment_snapshot(),
    }


def _artifact_index(result_root: Path, *, excluded: set[Path]) -> list[dict[str, Any]]:
    rows = []
    excluded_resolved = {path.resolve() for path in excluded}
    for path in sorted(item for item in result_root.rglob("*") if item.is_file()):
        if path.resolve() in excluded_resolved:
            continue
        rows.append(
            {
                "path": str(path.relative_to(result_root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
        )
    return rows


def _replay_certificates(result_root: Path, *, environment_sha256: str) -> list[dict[str, Any]]:
    certificates = []
    for path in sorted(result_root.glob("**/private/campaign.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        replay_payload = {
            "campaign_sha256": canonical_sha256(payload),
            "protocol_sha256": payload.get("protocol_sha256"),
            "environment_sha256": environment_sha256,
            "relative_artifact": str(path.relative_to(result_root)),
        }
        certificates.append({**replay_payload, "replay_certificate_sha256": canonical_sha256(replay_payload)})
    return certificates


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo_root, text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"

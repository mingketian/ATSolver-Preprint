"""Environment and reproducibility audit for V3 timing-sensitive artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

from pydantic import Field

from agentic_solver.config import is_live_api_enabled
from agentic_solver.dependencies import dependency_report
from agentic_solver.schemas import StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value


class V3EnvironmentSnapshot(StrictModel):
    """Machine and dependency snapshot for interpreting local CPU timings."""

    python_version: str
    python_executable: str
    platform: str
    system: str
    release: str
    machine: str
    processor: str
    cpu_count: int | None
    live_api_enabled: bool
    package_versions: dict[str, str | None] = Field(default_factory=dict)
    dependency_availability: dict[str, bool] = Field(default_factory=dict)


class V3InputArtifactAuditRow(StrictModel):
    """One input artifact referenced by a V3 reproducibility audit."""

    label: str
    path: str
    exists: bool
    byte_size: int | None = None
    sha256: str | None = None
    file_count: int | None = None
    directory: bool = False
    selected_files: list[str] = Field(default_factory=list)


class V3TimingRiskAssessment(StrictModel):
    """Conservative claim level for timing-sensitive V3 evidence."""

    claim_level: str
    risk_factors: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)


class V3EnvironmentAuditManifest(StrictModel):
    """Generated environment audit manifest."""

    audit_id: str
    output_dir: str
    created_at: str
    environment_json: str
    input_artifacts_json: str
    input_artifacts_csv: str
    timing_risk_json: str
    report_md: str
    manifest_json: str
    input_count: int


def build_v3_environment_audit(
    *,
    audit_id: str,
    input_artifacts: dict[str, Path],
    output_dir: Path,
) -> V3EnvironmentAuditManifest:
    """Write a reproducibility audit for already generated V3 experiment artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = collect_environment_snapshot()
    artifact_rows = [_audit_input_artifact(label, path) for label, path in sorted(input_artifacts.items())]
    timing_risk = assess_timing_risk(artifact_rows)

    environment_json = output_dir / "v3_environment_snapshot.json"
    input_artifacts_json = output_dir / "v3_input_artifact_audit_rows.json"
    input_artifacts_csv = output_dir / "v3_input_artifact_audit_rows.csv"
    timing_risk_json = output_dir / "v3_timing_risk_assessment.json"
    report_md = output_dir / "v3_environment_reproducibility_report.md"
    manifest_json = output_dir / "v3_environment_audit_manifest.json"

    _write_json(environment_json, environment.model_dump(mode="json"))
    _write_json(input_artifacts_json, [row.model_dump(mode="json") for row in artifact_rows])
    _write_csv(input_artifacts_csv, [row.model_dump(mode="json") for row in artifact_rows], list(V3InputArtifactAuditRow.model_fields))
    _write_json(timing_risk_json, timing_risk.model_dump(mode="json"))
    report_md.write_text(_markdown_report(audit_id, environment, artifact_rows, timing_risk), encoding="utf-8")

    manifest = V3EnvironmentAuditManifest(
        audit_id=audit_id,
        output_dir=str(output_dir),
        created_at=utc_now().isoformat(),
        environment_json=str(environment_json),
        input_artifacts_json=str(input_artifacts_json),
        input_artifacts_csv=str(input_artifacts_csv),
        timing_risk_json=str(timing_risk_json),
        report_md=str(report_md),
        manifest_json=str(manifest_json),
        input_count=len(artifact_rows),
    )
    _write_json(manifest_json, manifest.model_dump(mode="json"))
    return manifest


def collect_environment_snapshot() -> V3EnvironmentSnapshot:
    """Collect local runtime metadata without exposing secrets."""
    package_names = ["numpy", "scipy", "pyamg", "matplotlib", "networkx", "pydantic", "langgraph"]
    versions = {name: _package_version(name) for name in package_names}
    return V3EnvironmentSnapshot(
        python_version=sys.version,
        python_executable=sys.executable,
        platform=platform.platform(),
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        processor=platform.processor(),
        cpu_count=os.cpu_count(),
        live_api_enabled=is_live_api_enabled(),
        package_versions=versions,
        dependency_availability=dependency_report(),
    )


def assess_timing_risk(rows: list[V3InputArtifactAuditRow]) -> V3TimingRiskAssessment:
    """Assign conservative timing claim level from artifact availability."""
    risk_factors: list[str] = [
        "wall-clock timings are local CPU measurements and should not be treated as hardware-independent performance",
        "SciPy/PyAMG solver timings can vary with BLAS, CPU, OS scheduling, and cache state",
    ]
    missing = [row.label for row in rows if not row.exists]
    if missing:
        risk_factors.append(f"missing input artifacts: {', '.join(missing)}")
    if not rows:
        risk_factors.append("no input artifacts were supplied")
    recommended = [
        "report environment metadata alongside every timing table",
        "repeat key comparisons across more runs and include confidence intervals",
        "add independent reruns on a second machine before making strong wall-clock performance claims",
        "keep deterministic residual validation separate from timing comparisons",
    ]
    claim_level = "local_reproducibility_only" if missing or not rows else "single_machine_timing_evidence"
    return V3TimingRiskAssessment(
        claim_level=claim_level,
        risk_factors=risk_factors,
        recommended_next_steps=recommended,
    )


def _audit_input_artifact(label: str, path: Path) -> V3InputArtifactAuditRow:
    """Hash a file or selected files in a directory for reproducibility tracking."""
    resolved = path.resolve()
    if not resolved.exists():
        return V3InputArtifactAuditRow(label=label, path=str(resolved), exists=False)
    if resolved.is_dir():
        selected = _selected_directory_files(resolved)
        digest = hashlib.sha256()
        total_bytes = 0
        for file_path in selected:
            relative = str(file_path.relative_to(resolved))
            payload = file_path.read_bytes()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(payload)
            total_bytes += len(payload)
        return V3InputArtifactAuditRow(
            label=label,
            path=str(resolved),
            exists=True,
            byte_size=total_bytes,
            sha256=digest.hexdigest(),
            file_count=len(selected),
            directory=True,
            selected_files=[str(file_path.relative_to(resolved)) for file_path in selected],
        )
    payload = resolved.read_bytes()
    return V3InputArtifactAuditRow(
        label=label,
        path=str(resolved),
        exists=True,
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        file_count=1,
        directory=False,
        selected_files=[resolved.name],
    )


def _selected_directory_files(path: Path) -> list[Path]:
    """Select deterministic text/data artifacts from an output directory."""
    allowed_suffixes = {".json", ".jsonl", ".csv", ".md", ".txt"}
    return sorted(file_path for file_path in path.iterdir() if file_path.is_file() and file_path.suffix in allowed_suffixes)


def _package_version(package_name: str) -> str | None:
    """Return installed package version if available."""
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _markdown_report(
    audit_id: str,
    environment: V3EnvironmentSnapshot,
    artifact_rows: list[V3InputArtifactAuditRow],
    timing_risk: V3TimingRiskAssessment,
) -> str:
    """Render a teacher/reviewer-facing reproducibility report."""
    lines = [
        f"# V3 Environment and Reproducibility Audit: `{audit_id}`",
        "",
        "This report records the local runtime environment and hashes the input artifacts used for timing-sensitive V3 claims. It does not rerun solvers and does not use live API tokens.",
        "",
        "## Environment",
        "",
        f"- Python: `{environment.python_version.splitlines()[0]}`",
        f"- Executable: `{environment.python_executable}`",
        f"- Platform: `{environment.platform}`",
        f"- CPU count: `{environment.cpu_count}`",
        f"- Live API enabled: `{environment.live_api_enabled}`",
        "",
        "## Package Versions",
        "",
        "| package | version | available |",
        "|---|---|---:|",
    ]
    for package, version in sorted(environment.package_versions.items()):
        lines.append(f"| `{package}` | `{version or ''}` | {environment.dependency_availability.get(package, version is not None)} |")
    lines.extend(["", "## Input Artifacts", "", "| label | exists | files | bytes | sha256 |", "|---|---:|---:|---:|---|"])
    for row in artifact_rows:
        lines.append(
            f"| `{row.label}` | {row.exists} | {row.file_count or 0} | {row.byte_size or 0} | `{(row.sha256 or '')[:16]}` |"
        )
    lines.extend(
        [
            "",
            "## Timing Risk Assessment",
            "",
            f"- Claim level: `{timing_risk.claim_level}`",
            "",
            "Risk factors:",
        ]
    )
    lines.extend(f"- {item}" for item in timing_risk.risk_factors)
    lines.extend(["", "Recommended next steps:"])
    lines.extend(f"- {item}" for item in timing_risk.recommended_next_steps)
    lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, payload: object) -> None:
    """Write a redacted JSON artifact."""
    path.write_text(json.dumps(redact_value(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write rows to CSV with stable field order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in fieldnames})


def _csv_cell(value: object) -> str:
    """Serialize nested cells without losing structure."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value)

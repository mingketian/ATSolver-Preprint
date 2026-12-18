"""Verifier-backed memory cards from V3 parameter frontier experiments."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from agentic_solver.schemas import SolverActionSpec, SolverPolicy, StrictModel, utc_now
from agentic_solver.tracing.redaction import redact_value
from agentic_solver.workloads.parameter_frontier import FrontierMode, ParameterFrontierRow

ParameterFrontierEvidenceLabel = Literal["pareto_time_memory_tradeoff"]


class ParameterFrontierMemoryEntry(StrictModel):
    """One public memory card for a validated parameterized solver action."""

    memory_id: str
    created_at: datetime = Field(default_factory=utc_now)
    source_experiment_id: str
    source_artifact_dir: str | None = None
    case_id: str
    mode: FrontierMode
    action_id: str
    solver: str
    preconditioner: str
    scaling: str = "none"
    restart: int | None = None
    maxiter: int | None = None
    preconditioner_options: dict[str, Any] = Field(default_factory=dict)
    verified_deployment_time_sec: float
    setup_time_sec: float | None = None
    solve_time_sec: float | None = None
    verify_time_sec: float | None = None
    memory_estimate_bytes: int | None = None
    factor_nnz: int | None = None
    fill_ratio: float | None = None
    true_relative_residual: float | None = None
    residual_ratio_to_target: float | None = None
    pareto_optimal: bool = True
    evidence_label: ParameterFrontierEvidenceLabel = "pareto_time_memory_tradeoff"
    parameter_memory_key: str
    public_evidence_only: bool = True
    evidence: dict[str, Any] = Field(default_factory=dict)


class ParameterFrontierMemoryArtifacts(StrictModel):
    """Files emitted by parameter frontier memory construction."""

    output_dir: str
    memory_json: str
    provider_policies_json: str
    summary_json: str


class ParameterFrontierMemorySummary(StrictModel):
    """Summary for parameter frontier memory construction."""

    source_rows_path: str
    source_artifact_dir: str | None = None
    input_row_count: int
    accepted_pareto_row_count: int
    memory_entry_count: int
    provider_policy_count: int
    case_ids: list[str] = Field(default_factory=list)
    solvers: dict[str, int] = Field(default_factory=dict)
    preconditioners: dict[str, int] = Field(default_factory=dict)


def parameter_frontier_memory_key(row: ParameterFrontierRow) -> str:
    """Build a deterministic key for one validated parameter action."""
    return "|".join(
        [
            f"experiment={row.experiment_id}",
            f"case={row.case_id}",
            f"mode={row.mode}",
            f"action={row.action_id}",
            f"solver={row.solver}",
            f"preconditioner={row.preconditioner}",
            f"restart={row.restart}",
            f"maxiter={row.maxiter}",
            f"options={_canonical_json(_safe_options(row.options_json))}",
        ]
    )


def load_parameter_frontier_rows(path: Path) -> list[ParameterFrontierRow]:
    """Load rows emitted by ``run_v3_parameter_frontier``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [ParameterFrontierRow.model_validate(item) for item in raw]


def build_parameter_frontier_memory_entries(
    rows: list[ParameterFrontierRow],
    *,
    source_artifact_dir: Path | None = None,
) -> list[ParameterFrontierMemoryEntry]:
    """Convert accepted Pareto rows into verifier-backed memory cards."""
    entries: list[ParameterFrontierMemoryEntry] = []
    for row in rows:
        if not row.accepted or not row.pareto_optimal or row.verified_deployment_time_sec is None:
            continue
        options = _action_options_from_row(row)
        key = parameter_frontier_memory_key(row)
        entries.append(
            ParameterFrontierMemoryEntry(
                memory_id=_memory_id(key),
                source_experiment_id=row.experiment_id,
                source_artifact_dir=str(source_artifact_dir) if source_artifact_dir else None,
                case_id=row.case_id,
                mode=row.mode,
                action_id=row.action_id,
                solver=row.solver,
                preconditioner=row.preconditioner,
                scaling=row.scaling,
                restart=row.restart,
                maxiter=row.maxiter,
                preconditioner_options=options,
                verified_deployment_time_sec=row.verified_deployment_time_sec,
                setup_time_sec=row.setup_time_sec,
                solve_time_sec=row.solve_time_sec,
                verify_time_sec=row.verify_time_sec,
                memory_estimate_bytes=row.memory_estimate_bytes,
                factor_nnz=row.factor_nnz,
                fill_ratio=row.fill_ratio,
                true_relative_residual=row.true_relative_residual,
                residual_ratio_to_target=row.residual_ratio_to_target,
                parameter_memory_key=key,
                evidence={
                    "source": "parameter_frontier",
                    "accepted_by": "deterministic_validator",
                    "selection_rule": "accepted_pareto_time_memory_tradeoff",
                    "memory_use": "seed_future_typed_policy_only_revalidate_before_success_claim",
                },
            )
        )
    entries.sort(
        key=lambda entry: (
            entry.verified_deployment_time_sec,
            entry.memory_estimate_bytes if entry.memory_estimate_bytes is not None else 0,
            entry.memory_id,
        )
    )
    return entries


def memory_entry_to_solver_policy(entry: ParameterFrontierMemoryEntry) -> SolverPolicy:
    """Convert one public memory card into a typed provider policy seed."""
    return SolverPolicy(
        primary=SolverActionSpec(
            solver=entry.solver,
            preconditioner=entry.preconditioner,
            scaling=entry.scaling,  # type: ignore[arg-type]
            restart=entry.restart,
            maxiter=entry.maxiter,
            preconditioner_options=dict(entry.preconditioner_options),
        ),
        rationale=(
            "Verifier-backed parameter frontier memory. This policy is a seed only; "
            "success still requires real execution and deterministic validation. "
            f"memory_id={entry.memory_id}"
        ),
    )


def memory_entries_to_solver_policies(entries: list[ParameterFrontierMemoryEntry]) -> list[SolverPolicy]:
    """Convert memory entries into typed policies in sorted memory order."""
    return [memory_entry_to_solver_policy(entry) for entry in entries]


def write_parameter_frontier_memory_artifacts(
    *,
    rows_path: Path,
    output_dir: Path,
    source_artifact_dir: Path | None = None,
) -> tuple[list[ParameterFrontierMemoryEntry], list[SolverPolicy], ParameterFrontierMemorySummary, ParameterFrontierMemoryArtifacts]:
    """Build memory and provider policy artifacts from a frontier rows file."""
    rows = load_parameter_frontier_rows(rows_path)
    entries = build_parameter_frontier_memory_entries(rows, source_artifact_dir=source_artifact_dir)
    policies = memory_entries_to_solver_policies(entries)
    output_dir.mkdir(parents=True, exist_ok=True)

    memory_path = output_dir / "parameter_frontier_memory.json"
    policies_path = output_dir / "parameter_frontier_provider_policies.json"
    summary_path = output_dir / "parameter_frontier_memory_summary.json"
    memory_payload = [entry.model_dump(mode="json") for entry in entries]
    policy_payload = {"policies": [policy.model_dump(mode="json") for policy in policies]}
    summary = ParameterFrontierMemorySummary(
        source_rows_path=str(rows_path),
        source_artifact_dir=str(source_artifact_dir) if source_artifact_dir else None,
        input_row_count=len(rows),
        accepted_pareto_row_count=len([row for row in rows if row.accepted and row.pareto_optimal]),
        memory_entry_count=len(entries),
        provider_policy_count=len(policies),
        case_ids=sorted({entry.case_id for entry in entries}),
        solvers=_counts(entry.solver for entry in entries),
        preconditioners=_counts(entry.preconditioner for entry in entries),
    )
    memory_path.write_text(json.dumps(redact_value(memory_payload), indent=2, sort_keys=True), encoding="utf-8")
    policies_path.write_text(json.dumps(redact_value(policy_payload), indent=2, sort_keys=True), encoding="utf-8")
    summary_path.write_text(json.dumps(redact_value(summary.model_dump(mode="json")), indent=2, sort_keys=True), encoding="utf-8")
    artifacts = ParameterFrontierMemoryArtifacts(
        output_dir=str(output_dir),
        memory_json=str(memory_path),
        provider_policies_json=str(policies_path),
        summary_json=str(summary_path),
    )
    return entries, policies, summary, artifacts


def _action_options_from_row(row: ParameterFrontierRow) -> dict[str, Any]:
    options = _safe_options(row.options_json)
    options.pop("restart", None)
    options.pop("scaling", None)
    return options


def _safe_options(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _memory_id(key: str) -> str:
    return "param_frontier_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))

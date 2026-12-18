"""Evidence-backed preconditioner handle extraction for V3 workloads."""

from __future__ import annotations

import hashlib
from typing import Iterable

from pydantic import Field

from agentic_solver.benchmark.schemas import BenchmarkRunRecord, MultiRHSRunRecord
from agentic_solver.schemas import StrictModel
from agentic_solver.workloads.schemas import (
    PreconditionerCacheEntry,
    PreconditionerHandle,
    SetupReuseMode,
    WorkloadRunResult,
)


class WorkloadPreconditionerCache(StrictModel):
    """Small local cache of verifier-backed preconditioner setup evidence."""

    entries: dict[str, PreconditionerCacheEntry] = Field(default_factory=dict)

    def record_result(self, result: WorkloadRunResult) -> list[PreconditionerCacheEntry]:
        """Ingest handles from one workload result and update evidence counters."""
        updated: list[PreconditionerCacheEntry] = []
        for handle in result.preconditioner_handles:
            existing = self.entries.get(handle.cache_key)
            if existing is None:
                existing = PreconditionerCacheEntry(handle=handle)
            if handle.all_rhs_accepted:
                existing.positive_evidence_count += 1
                amortized = result.summary.amortized_solver_sec_per_rhs
                if (
                    existing.best_amortized_solver_sec_per_rhs is None
                    or amortized < existing.best_amortized_solver_sec_per_rhs
                ):
                    existing.best_amortized_solver_sec_per_rhs = amortized
                    existing.handle = handle
            else:
                existing.negative_evidence_count += 1
            existing.notes.append(
                f"{result.setup_reuse_mode}: accepted={handle.all_rhs_accepted}, "
                f"rhs={handle.accepted_rhs_count}/{handle.rhs_count}"
            )
            self.entries[handle.cache_key] = existing
            updated.append(existing)
        return updated

    def compatible_handles(
        self,
        workflow_id: str | None = None,
        preconditioner_type: str | None = None,
        min_rhs_count: int | None = None,
    ) -> list[PreconditionerHandle]:
        """Return cached handles matching simple workflow/reuse constraints."""
        handles = [entry.handle for entry in self.entries.values()]
        if workflow_id is not None:
            handles = [handle for handle in handles if handle.workflow_id == workflow_id]
        if preconditioner_type is not None:
            handles = [handle for handle in handles if handle.preconditioner_type == preconditioner_type]
        if min_rhs_count is not None:
            handles = [handle for handle in handles if handle.valid_for_rhs_count >= min_rhs_count]
        return handles


def handles_from_multi_rhs_record(
    workload_id: str,
    record: MultiRHSRunRecord,
    setup_reuse_mode: SetupReuseMode,
) -> list[PreconditionerHandle]:
    """Extract setup handles from per-RHS traces without trusting text-only evidence."""
    setup_records = _records_with_observed_setup(record.records)
    if not setup_records and record.records:
        setup_records = [record.records[0]]
    return [
        _handle_from_record(
            workload_id=workload_id,
            record=record,
            run_record=run_record,
            setup_reuse_mode=setup_reuse_mode,
            valid_for_rhs_count=record.rhs_count if setup_reuse_mode == "shared_setup" else 1,
        )
        for run_record in setup_records
    ]


def _records_with_observed_setup(records: Iterable[BenchmarkRunRecord]) -> list[BenchmarkRunRecord]:
    """Return RHS records whose trace actually paid preprocess/setup cost."""
    observed: list[BenchmarkRunRecord] = []
    for record in records:
        trace = record.execution_trace
        setup = float(trace.setup_time_sec or 0.0)
        preprocess = float(trace.preprocess_time_sec or 0.0)
        if setup > 0.0 or preprocess > 0.0:
            observed.append(record)
    return observed


def _handle_from_record(
    workload_id: str,
    record: MultiRHSRunRecord,
    run_record: BenchmarkRunRecord,
    setup_reuse_mode: SetupReuseMode,
    valid_for_rhs_count: int,
) -> PreconditionerHandle:
    """Create one deterministic handle from a real execution trace."""
    trace = run_record.execution_trace
    metadata = dict(trace.preconditioner_metadata)
    preconditioner_type = str(metadata.get("type") or run_record.workflow.preconditioner or "unknown")
    scaling = metadata.get("scaling", {})
    scaling_type = str(scaling.get("type") if isinstance(scaling, dict) else "none")
    cache_key = _stable_key(
        [
            workload_id,
            record.case_id,
            record.workflow_id,
            setup_reuse_mode,
            preconditioner_type,
            scaling_type,
            str(trace.target_tolerance),
            str(record.rhs_count),
        ]
    )
    handle_id = f"pch_{cache_key[:16]}"
    return PreconditionerHandle(
        handle_id=handle_id,
        cache_key=cache_key,
        workload_id=workload_id,
        workflow_id=record.workflow_id,
        setup_reuse_mode=setup_reuse_mode,
        preconditioner_type=preconditioner_type,
        scaling_type=scaling_type,
        rhs_count=record.rhs_count,
        valid_for_rhs_count=int(valid_for_rhs_count),
        accepted_rhs_count=record.accepted_rhs_count,
        all_rhs_accepted=record.all_rhs_accepted,
        source_trace_id=trace.trace_id,
        source_case_id=run_record.case_id,
        setup_time_sec=float(trace.setup_time_sec or 0.0),
        preprocess_time_sec=float(trace.preprocess_time_sec or 0.0),
        memory_estimate_bytes=trace.memory_estimate_bytes,
        incremental_preconditioner_memory_estimate_bytes=_metadata_int(metadata, "preconditioner_bytes_estimate"),
        factor_nnz=trace.factor_nnz,
        fill_ratio=trace.fill_ratio,
        metadata=metadata,
    )


def _stable_key(parts: list[str]) -> str:
    """Hash behavior-defining setup fields into a stable cache key."""
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _metadata_int(metadata: dict[str, object], key: str) -> int | None:
    """Extract an optional integer from backend metadata."""
    value = metadata.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None
